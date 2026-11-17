//! Blocking VoiSona account client: login, refresh, license status, URL lookup.

use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::time::Duration;

use anyhow::{Context, Result, bail};
use reqwest::blocking::{Client as HttpClient, Response};
use reqwest::header::{AUTHORIZATION, CONTENT_TYPE, HeaderMap, HeaderValue};
use serde::Deserialize;
use serde_json::{Value, json};
use uuid::Uuid;

use crate::model::StatusResponse;

const API_BASE: &str = "https://voisona.com/api/v1";
const BASIC_USER: &str = "mozart";
const BASIC_PASSWORD: &str = "xfGKApM)g7uS";
const USER_AGENT: &str = "voisona-sing-server/0.1";

#[derive(Debug, Clone)]
pub struct Credentials {
    pub email: String,
    pub password: String,
    pub app_uuid: Option<String>,
    pub client_version: String,
    pub plugin_type: String,
    pub os_name: String,
    pub api_enabled: bool,
    pub config_path: PathBuf,
}

impl Credentials {
    pub fn from_config(path: Option<PathBuf>) -> Result<Self> {
        let config_path = find_config(path)?;
        let text = fs::read_to_string(&config_path)
            .with_context(|| format!("could not read {}", config_path.display()))?;
        let value: Value = serde_json::from_str(&text)
            .with_context(|| format!("{} is not valid JSON", config_path.display()))?;
        let email = value
            .get("mail")
            .and_then(Value::as_str)
            .filter(|value| !value.is_empty())
            .context("config has no 'mail' value")?
            .to_string();
        let password = value
            .get("license_key")
            .and_then(Value::as_str)
            .filter(|value| !value.is_empty())
            .context("config has no 'license_key' value")?
            .to_string();

        Ok(Self {
            email,
            password,
            app_uuid: find_app_uuid(&config_path),
            client_version: "1.19.1".to_string(),
            plugin_type: "TSSinger".to_string(),
            os_name: "windows".to_string(),
            api_enabled: value
                .get("http_server_enabled")
                .and_then(Value::as_bool)
                .unwrap_or(true),
            config_path,
        })
    }
}

pub fn find_config(explicit: Option<PathBuf>) -> Result<PathBuf> {
    if let Some(path) = explicit {
        if path.is_file() {
            return Ok(path);
        }
        bail!("config file not found: {}", path.display());
    }
    if let Some(path) = env::var_os("VOISONA_CONFIG") {
        let path = PathBuf::from(path);
        if path.is_file() {
            return Ok(path);
        }
        bail!(
            "VOISONA_CONFIG does not point at a file: {}",
            path.display()
        );
    }

    let path = PathBuf::from("Techno-Speech/VoiSona Talk/Talker/config.json");
    if path.is_file() {
        return Ok(path);
    }
    bail!(
        "config file not found: {}; pass --config or set VOISONA_CONFIG",
        path.display()
    )
}

pub fn find_app_uuid(config_path: &Path) -> Option<String> {
    for parent in config_path.ancestors().skip(1) {
        let candidate = parent.join("app_uuid");
        if candidate.is_file()
            && let Ok(value) = fs::read_to_string(candidate)
        {
            let value = value.trim();
            if !value.is_empty() {
                return Some(value.to_string());
            }
        }
    }
    None
}

pub struct VoiSonaClient {
    http: HttpClient,
    base_url: String,
    credentials: Credentials,
    access: Option<String>,
    refresh: Option<String>,
    app_uuid: String,
}

#[derive(Debug, Deserialize)]
struct TokenResponse {
    access: String,
    #[serde(default)]
    refresh: Option<String>,
}

impl VoiSonaClient {
    pub fn new(credentials: Credentials) -> Result<Self> {
        let http = HttpClient::builder()
            .timeout(Duration::from_secs(120))
            .user_agent(USER_AGENT)
            .build()
            .context("could not build HTTP client")?;
        let app_uuid = credentials
            .app_uuid
            .clone()
            .unwrap_or_else(|| Uuid::new_v4().to_string());
        Ok(Self {
            http,
            base_url: API_BASE.to_string(),
            credentials,
            access: None,
            refresh: None,
            app_uuid,
        })
    }

    pub fn config_path(&self) -> &Path {
        &self.credentials.config_path
    }

    fn url(&self, path: &str) -> String {
        format!(
            "{}/{}",
            self.base_url.trim_end_matches('/'),
            path.trim_start_matches('/')
        )
    }

    fn nonce() -> String {
        // 32 bytes of request nonce, hex encoded.
        format!("{}{}", Uuid::new_v4().simple(), Uuid::new_v4().simple())
    }

    fn headers(&self, auth: bool) -> HeaderMap {
        let mut headers = HeaderMap::new();
        headers.insert(
            "TS-Auth",
            HeaderValue::from_str(&Self::nonce()).expect("hex nonce is a valid header"),
        );
        headers.insert(
            "TS-App-UUID",
            HeaderValue::from_str(&self.app_uuid).expect("UUID is a valid header"),
        );
        if auth && let Some(access) = &self.access {
            headers.insert(
                AUTHORIZATION,
                HeaderValue::from_str(&format!("Bearer {access}"))
                    .expect("token is a valid header"),
            );
        }
        headers
    }

    pub fn login(&mut self) -> Result<()> {
        if self.access.is_some() {
            return Ok(());
        }
        let body = json!({
            "email": self.credentials.email,
            "password": self.credentials.password,
            "version": self.credentials.client_version,
            "plugin_type": self.credentials.plugin_type,
            "os_name": self.credentials.os_name,
            "api_enabled": self.credentials.api_enabled,
        });
        let response = self
            .http
            .post(self.url("auth/token/"))
            .basic_auth(BASIC_USER, Some(BASIC_PASSWORD))
            .headers(self.headers(false))
            .header(CONTENT_TYPE, "application/json")
            .json(&body)
            .send()
            .context("login request failed")?;
        let response = ensure_success(response, "login")?;
        let token: TokenResponse = response.json().context("invalid login response")?;
        self.access = Some(token.access);
        self.refresh = token.refresh;
        Ok(())
    }

    pub fn refresh(&mut self) -> Result<()> {
        let Some(refresh) = self.refresh.clone() else {
            self.access = None;
            return self.login();
        };
        let response = self
            .http
            .post(self.url("auth/token/refresh/"))
            .basic_auth(BASIC_USER, Some(BASIC_PASSWORD))
            .headers(self.headers(false))
            .header(CONTENT_TYPE, "application/json")
            .json(&json!({ "refresh": refresh }))
            .send()
            .context("token refresh request failed")?;
        let response = ensure_success(response, "token refresh")?;
        let token: TokenResponse = response.json().context("invalid refresh response")?;
        self.access = Some(token.access);
        if let Some(refresh) = token.refresh {
            self.refresh = Some(refresh);
        }
        Ok(())
    }

    fn request(&mut self, method: reqwest::Method, path: &str, auth: bool) -> Result<Response> {
        if auth {
            self.login()?;
        }
        let mut response = self
            .http
            .request(method.clone(), self.url(path))
            .headers(self.headers(auth))
            .send()
            .with_context(|| format!("{method} {path} failed"))?;

        if auth && response.status() == reqwest::StatusCode::UNAUTHORIZED {
            self.refresh()?;
            response = self
                .http
                .request(method, self.url(path))
                .headers(self.headers(true))
                .send()
                .with_context(|| format!("{path} failed after token refresh"))?;
        }

        ensure_success(response, path)
    }

    pub fn license_status(&mut self) -> Result<StatusResponse> {
        let response = self.request(reqwest::Method::GET, "licenses/status/", true)?;
        response
            .json()
            .context("licenses/status response is not valid JSON")
    }

    pub fn get_stream(&self, url: &str) -> Result<Response> {
        let response = self
            .http
            .get(url)
            .send()
            .with_context(|| format!("CDN request failed: {url}"))?;
        ensure_success(response, "CDN download")
    }

    pub fn download_url(&mut self, filename: &str, version: &str) -> Result<String> {
        let path = format!(
            "voicefiles/{}/{}/download",
            encode_segment(filename),
            encode_segment(version)
        );
        let response = self.request(reqwest::Method::GET, &path, true)?;
        let text = response
            .text()
            .context("could not read download response")?;
        let text = text.trim();
        if text.is_empty() {
            bail!("download route returned an empty body");
        }
        let url = if text.starts_with('{') {
            let value: Value =
                serde_json::from_str(text).context("download route returned invalid JSON")?;
            value
                .get("download_url")
                .or_else(|| value.get("url"))
                .and_then(Value::as_str)
                .context("download response has no URL")?
                .to_string()
        } else {
            text.to_string()
        };
        if !(url.starts_with("https://") || url.starts_with("http://")) {
            bail!("download route returned an invalid URL: {url}");
        }
        Ok(url)
    }
}

fn ensure_success(response: Response, operation: &str) -> Result<Response> {
    let status = response.status();
    if status.is_success() {
        return Ok(response);
    }
    let body = response
        .text()
        .unwrap_or_default()
        .replace('\n', " ")
        .chars()
        .take(300)
        .collect::<String>();
    bail!(
        "{operation} failed with HTTP {status}{}",
        if body.is_empty() {
            String::new()
        } else {
            format!(": {body}")
        }
    )
}

fn encode_segment(value: &str) -> String {
    let mut output = String::with_capacity(value.len());
    for byte in value.bytes() {
        match byte {
            b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'-' | b'.' | b'_' | b'~' => {
                output.push(byte as char)
            }
            _ => output.push_str(&format!("%{byte:02X}")),
        }
    }
    output
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn encodes_spaces_but_keeps_dots() {
        assert_eq!(
            encode_segment("2.0.0 Cross-Lingual"),
            "2.0.0%20Cross-Lingual"
        );
        assert_eq!(encode_segment("x.tsnvoice"), "x.tsnvoice");
    }
}
