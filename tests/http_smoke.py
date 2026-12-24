"""Exercise the VOICEVOX-style HTTP interface against a running server."""
import argparse
import base64
import io
import json
import wave
from urllib.error import HTTPError
from urllib.parse import urlencode
from urllib.request import Request, urlopen
from uuid import UUID


def main(base: str, all_styles: bool) -> None:
    def call(path, params=None, body=None, status=200):
        url = base + path
        if params:
            url += "?" + urlencode(params)
        headers = {"Content-Type": "application/json"} if body is not None else {}
        try:
            with urlopen(Request(url, body, headers), timeout=120) as response:
                assert response.status == status
                return response.headers.get_content_type(), response.read()
        except HTTPError as exc:
            if exc.code != status:
                raise
            return exc.headers.get_content_type(), exc.read()

    assert b"/speakers" in call("/")[1]
    call("/api/voices", status=404)
    call("/api/synthesis", body=b"{}", status=404)
    speakers = json.loads(call("/speakers")[1])
    assert speakers
    ids = set()
    for speaker in speakers:
        assert speaker["name"] and speaker["version"]
        uuid = speaker["speaker_uuid"]
        UUID(uuid)
        info = json.loads(call("/speaker_info", {"speaker_uuid": uuid})[1])
        assert info["policy"] and base64.b64decode(info["portrait"]).startswith(b"\x89PNG")
        assert [s["id"] for s in info["style_infos"]] == [s["id"] for s in speaker["styles"]]
        for style in speaker["styles"]:
            assert style["type"] == "talk" and style["name"]
            assert isinstance(style["id"], int) and style["id"] not in ids
            ids.add(style["id"])
        by_url = json.loads(call("/speaker_info", {"speaker_uuid": uuid, "resource_format": "url"})[1])
        assert by_url["style_infos"][0]["icon"].startswith("data:image/png;base64,")

    if all_styles:
        print(len(speakers), "speakers,", len(ids), "styles", flush=True)

    style_id = speakers[0]["styles"][0]["id"]
    params = {"speaker": style_id}
    call("/speaker_info", {"speaker_uuid": "unknown"}, status=404)
    call("/audio_query", {"speaker": max(ids)+1, "text": "あ"}, b"", 404)
    for invalid in [" ", "あ"*1001]:
        call("/audio_query", dict(params, text=invalid), b"", 422)
    caption = "こんにちは。123円です。"
    content, query = call("/audio_query", dict(params, text=caption), b"")
    assert content == "application/json"
    obj = json.loads(query)
    assert obj["text"] == caption and obj["speaker"] == style_id
    call("/synthesis", {"speaker": max(ids)+1}, query, 404)
    call("/synthesis", params, json.dumps(dict(obj, speedScale=0)).encode(), 422)
    call("/synthesis", params, json.dumps(dict(obj, text="")).encode(), 422)

    def render(parameters, data):
        content, wav = call("/synthesis", parameters, data)
        assert content == "audio/wav"
        with wave.open(io.BytesIO(wav)) as audio:
            assert (audio.getnchannels(), audio.getframerate(), audio.getsampwidth()) == (1, 48000, 2)
            frames = audio.getnframes()
            samples = audio.readframes(frames)
            assert len(samples) == frames * 2 and any(samples)
            return frames

    normal = render(params, query)
    assert render(None, query) == normal
    fast = render(params, json.dumps(dict(obj, speedScale=1.5)).encode())
    assert fast < normal
    print(speakers[0]["name"], style_id, normal, fast, "samples")

    if all_styles:
        for speaker in speakers:
            for style in speaker["styles"]:
                params = {"speaker": style["id"]}
                _, query = call("/audio_query", dict(params, text="こんにちは。"), b"")
                frames = render(params, query)
                print(speaker["name"], style["name"], style["id"], frames, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("base", nargs="?", default="http://127.0.0.1:3000")
    parser.add_argument("--all-styles", action="store_true")
    args = parser.parse_args()
    main(args.base, args.all_styles)
