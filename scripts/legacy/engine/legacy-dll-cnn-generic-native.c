/* Research-only native boundary tracing. No on-disk DLL modifications.
 * Args: DLL RunCNN1|RunCNN2 convRVA mmRVA inputFloats outputFloats dumpdir detailed
 * RVA values are supplied by automatic discovery, never selected by voice name.
 * Hooks are sequential and restored around each original call; not a production backend.
 */
#include <windows.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

#define CONV_ARGS uint64_t a1,uint64_t a2,uint64_t a3,uint64_t a4,uint64_t a5,uint64_t a6,uint64_t a7,uint64_t a8,uint64_t a9,uint64_t a10,uint64_t a11,uint64_t a12,uint64_t a13,uint64_t a14,uint64_t a15,uint64_t a16,uint64_t a17,uint64_t a18,uint64_t a19,uint64_t a20,uint64_t a21,uint64_t a22,uint64_t a23,uint64_t a24,uint64_t a25
#define CONV_PASS a1,a2,a3,a4,a5,a6,a7,a8,a9,a10,a11,a12,a13,a14,a15,a16,a17,a18,a19,a20,a21,a22,a23,a24,a25
typedef void (WINAPI *conv_fn)(CONV_ARGS);
typedef void (WINAPI *mm_fn)(uint64_t,uint64_t,uint64_t,uint64_t,uint64_t,uint64_t,uint64_t,uint64_t,uint64_t);
typedef struct { unsigned char *target, original[12], jump[12]; } hook_state;
static hook_state conv_hook,mm_hook,root_hook;
static uintptr_t imagebase,imagesize;
static FILE *trace;
static const char *dumpdir;
static unsigned conv_index,mm_index,case_index;
static int detailed;
static unsigned expected_conv;
static int full_case(void){return detailed==2 || case_index==0;}
static void patch(hook_state *,int);
static unsigned slots[4096],slot_count,root_count;
static float *api_input,*api_output;
static size_t api_ni,api_no;
static FILE *states,*results;
static uintptr_t result_candidates[4096][4];
typedef uint64_t (WINAPI *root_fn)(uint64_t,uint64_t,uint64_t,uint64_t,uint64_t,uint64_t);
static int readable(uintptr_t p,size_t n,MEMORY_BASIC_INFORMATION *m) {
    if(!VirtualQuery((void *)p,m,sizeof *m))return 0;
    return m->State==MEM_COMMIT && !(m->Protect&(PAGE_NOACCESS|PAGE_GUARD)) && p+n>=p && p+n<=(uintptr_t)m->BaseAddress+m->RegionSize;
}
static void span_json(uintptr_t p) {
    MEMORY_BASIC_INFORMATION m;
    if(!readable(p,1,&m)){fputs("null",states);return;}
    fprintf(states,"{\"base\":\"0x%llx\",\"size\":%llu,\"allocation_base\":\"0x%llx\",\"protect\":%u,\"state\":%u}",(unsigned long long)(uintptr_t)m.BaseAddress,(unsigned long long)m.RegionSize,(unsigned long long)(uintptr_t)m.AllocationBase,(unsigned)m.Protect,(unsigned)m.State);
}
static uint64_t WINAPI on_root(uint64_t a1,uint64_t a2,uint64_t a3,uint64_t a4,uint64_t a5,uint64_t a6) {
    root_count++;
    fprintf(states,"{\"case\":%u,\"first6args\":[\"0x%llx\",\"0x%llx\",\"0x%llx\",\"0x%llx\",\"0x%llx\",\"0x%llx\"],\"table_ptr\":\"0x%llx\",\"table_span\":",case_index,(unsigned long long)a1,(unsigned long long)a2,(unsigned long long)a3,(unsigned long long)a4,(unsigned long long)a5,(unsigned long long)a6,(unsigned long long)a4);
    span_json(a4);
    fprintf(states,",\"api\":{\"input_ptr\":\"0x%llx\",\"output_ptr\":\"0x%llx\",\"input_bytes\":%llu,\"output_bytes\":%llu},\"table_slots\":[",(unsigned long long)(uintptr_t)api_input,(unsigned long long)(uintptr_t)api_output,(unsigned long long)api_ni*4,(unsigned long long)api_no*4);
    for(unsigned i=0;i<slot_count;i++) {
        uintptr_t location=a4+(uintptr_t)slots[i]*8; MEMORY_BASIC_INFORMATION m;
        if(!readable(location,8,&m))exit(31);
        uintptr_t p;memcpy(&p,(void *)location,8);
        fprintf(states,"%s{\"slot\":%u,\"slot_address\":\"0x%llx\",\"pointer\":\"0x%llx\",\"readable\":",i?",":"",slots[i],(unsigned long long)location,(unsigned long long)p);
        span_json(p);fputc('}',states);
    }
    fputs("],\"root_inputs\":[",states);
    unsigned inputs=0;
    for(unsigned i=0;i<slot_count;i++) {
        uintptr_t p;MEMORY_BASIC_INFORMATION m;memcpy(&p,(void *)(uintptr_t)(a4+(uintptr_t)slots[i]*8),8);
        if(readable(p,api_ni*4,&m) && !memcmp((void *)p,api_input,api_ni*4)) {
            char path[4096];snprintf(path,sizeof path,"%s/case%u-root-input.f32",dumpdir,case_index);
            FILE *f=fopen(path,"wb");if(!f||fwrite((void *)p,4,api_ni,f)!=api_ni)exit(32);fclose(f);
            fprintf(states,"%s{\"slot\":%u,\"pointer\":\"0x%llx\",\"bytes\":%llu,\"api_input_bitwise_equal\":true}",inputs++?",":"",slots[i],(unsigned long long)p,(unsigned long long)api_ni*4);
        }
    }
    fputs("]}\n",states);fflush(states);
    patch(&root_hook,0);uint64_t r=((root_fn)root_hook.target)(a1,a2,a3,a4,a5,a6);patch(&root_hook,1);
    memset(result_candidates,0,sizeof result_candidates);
    for(unsigned i=0;i<slot_count;i++) {
        uintptr_t p;MEMORY_BASIC_INFORMATION m;memcpy(&p,(void *)(uintptr_t)(a4+(uintptr_t)slots[i]*8),8);
        for(unsigned j=0;j<4;j++)if(readable(p+j*8,8,&m))memcpy(&result_candidates[i][j],(void *)(p+j*8),8);
    }
    return r;
}


static void patch(hook_state *h,int enabled) {
    DWORD old;
    if(!VirtualProtect(h->target,12,PAGE_EXECUTE_READWRITE,&old)) exit(21);
    memcpy(h->target,enabled?h->jump:h->original,12);
    FlushInstructionCache(GetCurrentProcess(),h->target,12);
    VirtualProtect(h->target,12,old,&old);
}
static void prepare(hook_state *h,uintptr_t rva,void *fn) {
    h->target=(unsigned char *)(imagebase+rva);
    memcpy(h->original,h->target,12);
    h->jump[0]=0x48; h->jump[1]=0xb8;
    uintptr_t address=(uintptr_t)fn; memcpy(h->jump+2,&address,8);
    h->jump[10]=0xff; h->jump[11]=0xe0;
}
static uint64_t product(uint64_t a,uint64_t b,uint64_t c,uint64_t d) {
    if(!a||!b||!c||!d||a>20000000/b||a*b>20000000/c||a*b*c>20000000/d) exit(22);
    return a*b*c*d;
}
static void dump(const char *kind,unsigned index,const char *which,const void *p,uint64_t n) {
    char path[4096];snprintf(path,sizeof path,"%s/case%u-%s-%03u-%s.f32",dumpdir,case_index,kind,index,which);
    FILE *f=fopen(path,"wb");if(!f||fwrite(p,4,n,f)!=n)exit(23);fclose(f);
}
static int is_static(uintptr_t p) { return p>=imagebase && p<imagebase+imagesize; }
static void WINAPI on_conv(CONV_ARGS) {
    uint64_t args[]={a5,a6,a7,a8,a9,a10,a11,a12,a13,a14,a15,a16,a17,a18,a19,a20,a21,a22,a23,a24};
    uintptr_t ret=(uintptr_t)__builtin_return_address(0);
    uint64_t ni=product(a5,a6,a7,a8),no=product(a5,a13,a14,a12),nk=product(a9,a10,a11,a12);
    int generated=!is_static(a4); unsigned index=conv_index++;
    fprintf(trace,"{\"case\":%u,\"kind\":\"conv\",\"index\":%u,\"return_va\":\"0x%llx\",\"input_ptr\":\"0x%llx\",\"output_ptr\":\"0x%llx\",\"kernel_ptr\":\"0x%llx\",\"kernel_static\":%s,\"kernel_va\":\"0x%llx\",\"trailing_stack_arg25\":%llu,\"args\":[",case_index,index,(unsigned long long)(ret-imagebase+0x180000000ULL),(unsigned long long)a3,(unsigned long long)a2,(unsigned long long)a4,generated?"false":"true",generated?0ULL:(unsigned long long)(a4-imagebase+0x180000000ULL),(unsigned long long)a25);
    for(int i=0;i<20;i++)fprintf(trace,"%s%llu",i?",":"",(unsigned long long)args[i]);
    fprintf(trace,"]}\n");fflush(trace);
    if(full_case())dump("conv",index,"input",(void *)(uintptr_t)a3,ni);
    if(generated && full_case())dump("conv",index,"kernel",(void *)(uintptr_t)a4,nk);
    patch(&conv_hook,0);((conv_fn)conv_hook.target)(CONV_PASS);patch(&conv_hook,1);
    if(full_case() || index+3>=expected_conv)dump("conv",index,"output",(void *)(uintptr_t)a2,no);
}
static void WINAPI on_mm(uint64_t a1,uint64_t a2,uint64_t a3,uint64_t a4,uint64_t a5,uint64_t a6,uint64_t a7,uint64_t a8,uint64_t a9) {
    uintptr_t ret=(uintptr_t)__builtin_return_address(0);unsigned index=mm_index++;
    fprintf(trace,"{\"case\":%u,\"kind\":\"matmul\",\"index\":%u,\"return_va\":\"0x%llx\",\"output_ptr\":\"0x%llx\",\"lhs_ptr\":\"0x%llx\",\"lhs_static\":%s,\"lhs_va\":\"0x%llx\",\"rhs_ptr\":\"0x%llx\",\"args\":[%llu,%llu,%llu,%llu,%llu]}\n",case_index,index,(unsigned long long)(ret-imagebase+0x180000000ULL),(unsigned long long)a2,(unsigned long long)a3,is_static(a3)?"true":"false",is_static(a3)?(unsigned long long)(a3-imagebase+0x180000000ULL):0ULL,(unsigned long long)a4,(unsigned long long)a5,(unsigned long long)a6,(unsigned long long)a7,(unsigned long long)(uint32_t)a8,(unsigned long long)(uint32_t)a9);fflush(trace);
    if(full_case())dump("matmul",index,"rhs",(void *)(uintptr_t)a4,product(a7,a6,1,1));
    patch(&mm_hook,0);((mm_fn)mm_hook.target)(a1,a2,a3,a4,a5,a6,a7,a8,a9);patch(&mm_hook,1);
    dump("matmul",index,"output",(void *)(uintptr_t)a2,product(a5,a6,1,1));
}
static unsigned char ror(unsigned char x,unsigned n){return n?(x>>n)|(x<<(8-n)):x;}
int main(int argc,char **argv) {
    if(argc!=12)return 2; expected_conv=atoi(argv[11]);
    HMODULE dll=LoadLibraryA(argv[1]);if(!dll)return 3;
    imagebase=(uintptr_t)dll;
    IMAGE_DOS_HEADER *dos=(IMAGE_DOS_HEADER *)dll;
    IMAGE_NT_HEADERS64 *nt=(IMAGE_NT_HEADERS64 *)(imagebase+dos->e_lfanew);
    imagesize=nt->OptionalHeader.SizeOfImage;
    prepare(&conv_hook,strtoull(argv[3],NULL,0),(void *)&on_conv);
    prepare(&mm_hook,strtoull(argv[4],NULL,0),(void *)&on_mm);
    prepare(&root_hook,strtoull(argv[9],NULL,0),(void *)&on_root);
    FILE *sf=fopen(argv[10],"r");if(!sf)return 30;
    while(slot_count<4096 && fscanf(sf,"%u",&slots[slot_count])==1)slot_count++;fclose(sf);
    unsigned char encoded[50]={0};char plain[51];unsigned shifts[]={0,1,7};
    typedef int (WINAPI *init_fn)(unsigned,unsigned char *);
    typedef int (WINAPI *run_fn)(void *,const float *,float *);
    typedef void (WINAPI *end_fn)(void *);
    if(!((init_fn)GetProcAddress(dll,"Initialize"))(2,encoded))return 4;
    for(unsigned i=0;i<50;i++){unsigned source=i%2?49-i/2:i/2;plain[i]=~ror(ror(encoded[source],shifts[i%3]),4);}plain[50]=0;
    void *handle=(void *)(uintptr_t)strtoull(plain+19,NULL,10);if(!handle)return 5;
    size_t ni=strtoull(argv[5],NULL,10),no=strtoull(argv[6],NULL,10);
    if(!ni||!no||ni>20000000||no>20000000)return 6;
    float *inraw=malloc((ni+32)*4),*outraw=malloc((no+32)*4),*baseraw=malloc((no+32)*4),*incopy=malloc(ni*4);
    if(!inraw||!outraw||!baseraw||!incopy)return 7;
    float *baseline=baseraw+16;
    float *input=inraw+16,*output=outraw+16;api_input=input;api_output=output;api_ni=ni;api_no=no;
    dumpdir=argv[7];detailed=atoi(argv[8]);
    char path[4096];snprintf(path,sizeof path,"%s/trace.jsonl",dumpdir);trace=fopen(path,"w");if(!trace)return 8;
    snprintf(path,sizeof path,"%s/states.jsonl",dumpdir);states=fopen(path,"w");if(!states)return 8;
    snprintf(path,sizeof path,"%s/root-results.jsonl",dumpdir);results=fopen(path,"w");if(!results)return 8;
    run_fn run=(run_fn)GetProcAddress(dll,argv[2]);if(!run)return 9;
    int failed=0;printf("{\"role\":\"%s\",\"cases\":[",argv[2]);
    for(case_index=0;case_index<4;case_index++) {
        for(size_t i=0;i<ni+32;i++)inraw[i]=123456.0f;
        for(size_t i=0;i<no+32;i++)outraw[i]=baseraw[i]=123456.0f;
        uint32_t state=case_index==2?0xcafebabe:0x12345678;
        for(size_t i=0;i<ni;i++){state^=state<<13;state^=state>>17;state^=state<<5;input[i]=case_index==0?((float)((int)((i*17)%251)-125)/512.0f):case_index==1?((float)(state&65535)/32768.0f-1):case_index==2?(0.375f*sinf((float)(i%1000)*0.031f)+0.125f*((float)(state&65535)/32768.0f-1)):0.0f;}
        memcpy(incopy,input,ni*4);
        conv_index=mm_index=root_count=0;patch(&conv_hook,1);patch(&mm_hook,1);patch(&root_hook,1);
        uint64_t begin=GetTickCount64();int ok=run(handle,input,output);uint64_t elapsed=GetTickCount64()-begin;
        patch(&conv_hook,0);patch(&mm_hook,0);patch(&root_hook,0);
        fprintf(results,"{\"case\":%u,\"matches\":[",case_index);unsigned matches=0;
        for(unsigned ri=0;ri<slot_count;ri++)for(unsigned rj=0;rj<4;rj++) {
            uintptr_t p=result_candidates[ri][rj];MEMORY_BASIC_INFORMATION rm;
            if(readable(p,no*4,&rm) && !memcmp((void *)p,output,no*4)) {
                fprintf(results,"%s{\"table_slot\":%u,\"tuple_offset\":%u,\"tensor_ptr\":\"0x%llx\",\"api_output_bitwise_equal\":true}",matches++?",":"",slots[ri],rj*8,(unsigned long long)p);
            }
        }
        fputs("]}\n",results);fflush(results);
        int plainok=run(handle,input,baseline),identical=plainok&&!memcmp(output,baseline,no*4),intact=1,input_same=!memcmp(input,incopy,ni*4);
        size_t finite=0;for(size_t i=0;i<no;i++)finite+=isfinite(output[i])?1:0;
        for(size_t i=0;i<16;i++)if(inraw[i]!=123456.0f||inraw[ni+16+i]!=123456.0f||outraw[i]!=123456.0f||outraw[no+16+i]!=123456.0f||baseraw[i]!=123456.0f||baseraw[no+16+i]!=123456.0f)intact=0;
        dump("api",0,"input",input,ni);dump("api",0,"output",output,no);
        printf("%s{\"case\":%u,\"ok\":%d,\"conv_calls\":%u,\"matmul_calls\":%u,\"elapsed_ms\":%llu,\"guards\":%d,\"finite\":%zu,\"output_count\":%zu,\"input_unchanged\":%s,\"root_calls\":%u,\"unhooked_bitwise_identical\":%s}",case_index?",":"",case_index,ok,conv_index,mm_index,(unsigned long long)elapsed,intact,finite,no,input_same?"true":"false",root_count,identical?"true":"false");fflush(stdout);
        if(!ok||!identical||!intact||!input_same||finite!=no||root_count!=1)failed=1;
    }
    puts("]}");fclose(trace);fclose(states);fclose(results);((end_fn)GetProcAddress(dll,"Finalize"))(handle);
    free(inraw);free(outraw);free(baseraw);free(incopy);FreeLibrary(dll);return failed;
}
