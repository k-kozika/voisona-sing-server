//! Small, blocking client for the VoiSona license/download API.
//!
//! The binary in `src/bin/download_all_song.rs` is the user-facing wrapper.
//! The library is kept separate so the catalog and transfer logic can be
//! tested or reused by the server.

pub mod api;
pub mod download;
pub mod model;
