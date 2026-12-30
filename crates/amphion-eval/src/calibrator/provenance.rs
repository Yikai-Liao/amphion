//! Pure-Rust calibration provenance helpers (SHA-256 dataset hashing, UTC ISO-8601
//! timestamps, and git revision discovery) for automated optimizer outputs.

use amphion_core::instruments::CalibrationProvenance;
use std::fs;
use std::path::Path;
use std::process::Command;
use std::time::{SystemTime, UNIX_EPOCH};

const SHA256_K: [u32; 64] = [
    0x428a_2f98, 0x7137_4491, 0xb5c0_fbcf, 0xe9b5_dba5, 0x3956_c25b, 0x59f1_11f1, 0x923f_82a4,
    0xab1c_5ed5, 0xd807_aa98, 0x1283_5b01, 0x2431_85be, 0x550c_7dc3, 0x72be_5d74, 0x80de_b1fe,
    0x9bdc_06a7, 0xc19b_f174, 0xe49b_69c1, 0xefbe_4786, 0x0fc1_9dc6, 0x240c_a1cc, 0x2de9_2c6f,
    0x4a74_84aa, 0x5cb0_a9dc, 0x76f9_88da, 0x983e_5152, 0xa831_c66d, 0xb003_27c8, 0xbf59_7fc7,
    0xc6e0_0bf3, 0xd5a7_9147, 0x06ca_6351, 0x1429_2967, 0x27b7_0a85, 0x2e1b_2138, 0x4d2c_6dfc,
    0x5338_0d13, 0x650a_7354, 0x766a_0abb, 0x81c2_c92e, 0x9272_2c85, 0xa2bf_e8a1, 0xa81a_664b,
    0xc24b_8b70, 0xc76c_51a3, 0xd192_e819, 0xd699_0624, 0xf40e_3585, 0x106a_a070, 0x19a4_c116,
    0x1e37_6c08, 0x2748_774c, 0x34b0_bcb5, 0x391c_0cb3, 0x4ed8_aa4a, 0x5b9c_ca4f, 0x682e_6ff3,
    0x748f_82ee, 0x78a5_636f, 0x84c8_7814, 0x8cc7_0208, 0x90be_fffa, 0xa450_6ceb, 0xbef9_a3f7,
    0xc671_78f2,
];

/// Streaming FIPS 180-4 SHA-256 hasher (100% pure Rust, zero external crates).
#[derive(Clone, Debug)]
pub struct Sha256Hasher {
    state: [u32; 8],
    buf: [u8; 64],
    buf_len: usize,
    total_bits: u64,
}

impl Default for Sha256Hasher {
    fn default() -> Self {
        Self::new()
    }
}

impl Sha256Hasher {
    /// Initializes a fresh SHA-256 state.
    pub fn new() -> Self {
        Self {
            state: [
                0x6a09_e667,
                0xbb67_ae85,
                0x3c6e_f372,
                0xa54f_f53a,
                0x510e_527f,
                0x9b05_688c,
                0x1f83_d9ab,
                0x5be0_cd19,
            ],
            buf: [0; 64],
            buf_len: 0,
            total_bits: 0,
        }
    }

    /// Feeds `data` into the SHA-256 digest state.
    pub fn update(&mut self, mut data: &[u8]) {
        self.total_bits = self.total_bits.wrapping_add((data.len() as u64) << 3);
        if self.buf_len > 0 {
            let take = (64 - self.buf_len).min(data.len());
            self.buf[self.buf_len..self.buf_len + take].copy_from_slice(&data[..take]);
            self.buf_len += take;
            data = &data[take..];
            if self.buf_len == 64 {
                let block = self.buf;
                self.compress(&block);
                self.buf_len = 0;
            }
        }
        while data.len() >= 64 {
            let mut block = [0_u8; 64];
            block.copy_from_slice(&data[..64]);
            self.compress(&block);
            data = &data[64..];
        }
        if !data.is_empty() {
            self.buf[..data.len()].copy_from_slice(data);
            self.buf_len = data.len();
        }
    }

    /// Finalizes the digest into 32 raw bytes.
    pub fn finalize(mut self) -> [u8; 32] {
        self.buf[self.buf_len] = 0x80;
        self.buf_len += 1;
        if self.buf_len > 56 {
            self.buf[self.buf_len..64].fill(0);
            let block = self.buf;
            self.compress(&block);
            self.buf_len = 0;
        }
        self.buf[self.buf_len..56].fill(0);
        self.buf[56..64].copy_from_slice(&self.total_bits.to_be_bytes());
        let block = self.buf;
        self.compress(&block);

        let mut out = [0_u8; 32];
        for (i, &word) in self.state.iter().enumerate() {
            out[i * 4..(i + 1) * 4].copy_from_slice(&word.to_be_bytes());
        }
        out
    }

    /// Finalizes the digest into a 64-character lowercase hex string.
    pub fn finalize_hex(self) -> String {
        let bytes = self.finalize();
        let mut s = String::with_capacity(64);
        const HEX: &[u8; 16] = b"0123456789abcdef";
        for b in bytes {
            s.push(HEX[(b >> 4) as usize] as char);
            s.push(HEX[(b & 0x0f) as usize] as char);
        }
        s
    }

    fn compress(&mut self, block: &[u8; 64]) {
        let mut w = [0_u32; 64];
        for i in 0..16 {
            w[i] = u32::from_be_bytes([
                block[i * 4],
                block[i * 4 + 1],
                block[i * 4 + 2],
                block[i * 4 + 3],
            ]);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }

        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut h] = self.state;
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let temp1 = h
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(SHA256_K[i])
                .wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let temp2 = s0.wrapping_add(maj);

            h = g;
            g = f;
            f = e;
            e = d.wrapping_add(temp1);
            d = c;
            c = b;
            b = a;
            a = temp1.wrapping_add(temp2);
        }

        self.state[0] = self.state[0].wrapping_add(a);
        self.state[1] = self.state[1].wrapping_add(b);
        self.state[2] = self.state[2].wrapping_add(c);
        self.state[3] = self.state[3].wrapping_add(d);
        self.state[4] = self.state[4].wrapping_add(e);
        self.state[5] = self.state[5].wrapping_add(f);
        self.state[6] = self.state[6].wrapping_add(g);
        self.state[7] = self.state[7].wrapping_add(h);
    }
}

/// Computes the 64-character lowercase SHA-256 hex digest of `data`.
pub fn sha256_hex(data: &[u8]) -> String {
    let mut h = Sha256Hasher::new();
    h.update(data);
    h.finalize_hex()
}

/// Computes a length-framed SHA-256 hex digest over a `(master.wav, score.mid)` dataset pair.
pub fn hash_calibration_dataset_files(master_wav: &Path, score_mid: &Path) -> Result<String, String> {
    let master_bytes = fs::read(master_wav)
        .map_err(|e| format!("failed reading '{}' for dataset hash: {e}", master_wav.display()))?;
    let midi_bytes = fs::read(score_mid)
        .map_err(|e| format!("failed reading '{}' for dataset hash: {e}", score_mid.display()))?;
    let mut h = Sha256Hasher::new();
    h.update(b"amphion-dataset-v1\n");
    h.update(&(master_bytes.len() as u64).to_le_bytes());
    h.update(&master_bytes);
    h.update(&(midi_bytes.len() as u64).to_le_bytes());
    h.update(&midi_bytes);
    Ok(h.finalize_hex())
}

/// Formats a Unix timestamp in seconds as exact UTC ISO-8601 (`YYYY-MM-DDTHH:MM:SSZ`).
pub fn utc_timestamp_iso8601_from_unix_secs(unix_secs: u64) -> String {
    let secs_of_day = unix_secs % 86_400;
    let hour = secs_of_day / 3_600;
    let min = (secs_of_day % 3_600) / 60;
    let sec = secs_of_day % 60;

    // Howard Hinnant's proleptic Gregorian civil_from_days algorithm.
    let z = (unix_secs / 86_400) as i64 + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = (z - era * 146_097) as u64; // [0, 146096]
    let yoe = (doe - doe / 1_460 + doe / 36_524 - doe / 146_096) / 365; // [0, 399]
    let y = yoe as i64 + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100); // [0, 365]
    let mp = (5 * doy + 2) / 153; // [0, 11]
    let day = doy - (153 * mp + 2) / 5 + 1; // [1, 31]
    let month = if mp < 10 { mp + 3 } else { mp - 9 }; // [1, 12]
    let year = y + i64::from(month <= 2);

    format!("{year:04}-{month:02}-{day:02}T{hour:02}:{min:02}:{sec:02}Z")
}

/// Returns the current wall-clock UTC time formatted as `YYYY-MM-DDTHH:MM:SSZ`.
pub fn utc_timestamp_now_iso8601() -> String {
    let secs = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_secs());
    utc_timestamp_iso8601_from_unix_secs(secs)
}

/// Resolves the current git HEAD commit SHA in `repo_root`, appending `"-dirty"` when
/// tracked files under `crates/` have uncommitted modifications, or falling back to `"unknown"`.
pub fn resolve_git_rev(repo_root: &Path) -> String {
    let Ok(out) = Command::new("git")
        .arg("-C")
        .arg(repo_root)
        .args(["rev-parse", "--short=12", "HEAD"])
        .output()
    else {
        return "unknown".to_string();
    };
    if out.status.success() {
        let mut s = String::from_utf8_lossy(&out.stdout).trim().to_string();
        if !s.is_empty() {
            let dirty = Command::new("git")
                .arg("-C")
                .arg(repo_root)
                .args([
                    "status",
                    "--porcelain",
                    "--untracked-files=no",
                    "--",
                    "crates/",
                ])
                .output()
                .is_ok_and(|st| st.status.success() && !st.stdout.is_empty());
            if dirty {
                s.push_str("-dirty");
            }
            return s;
        }
    }
    "unknown".to_string()
}

/// Builds a complete [`CalibrationProvenance`] record for an automated optimization run.
pub fn build_calibration_provenance(
    optimizer: impl Into<String>,
    repo_root: &Path,
    master_wav: &Path,
    score_mid: &Path,
    loss_before: f64,
    loss_after: f64,
    evaluations: usize,
) -> Result<CalibrationProvenance, String> {
    let dataset_sha256 = hash_calibration_dataset_files(master_wav, score_mid)?;
    Ok(CalibrationProvenance {
        optimizer: optimizer.into(),
        git_rev: resolve_git_rev(repo_root),
        dataset_sha256,
        loss_before,
        loss_after,
        evaluations,
        timestamp_utc: utc_timestamp_now_iso8601(),
    })
}

#[cfg(test)]
mod tests {
    use super::resolve_git_rev;
    use std::fs;
    use std::path::Path;
    use std::process::Command;
    use std::time::{SystemTime, UNIX_EPOCH};

    fn git(repo: &Path, args: &[&str]) {
        let status = Command::new("git")
            .arg("-C")
            .arg(repo)
            .args(args)
            .status()
            .expect("spawn git");
        assert!(status.success(), "git {args:?} failed");
    }

    #[test]
    fn resolve_git_rev_tags_only_tracked_changes_under_crates() {
        let unique = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let repo = std::env::temp_dir().join(format!("amphion_prov_git_test_{unique}"));
        let _ = fs::remove_dir_all(&repo);
        fs::create_dir_all(repo.join("crates")).unwrap();
        fs::create_dir_all(repo.join("data/presets")).unwrap();
        fs::write(repo.join("crates/lib.rs"), "pub fn v() -> u32 { 1 }\n").unwrap();
        fs::write(repo.join("data/presets/p.json"), "{}\n").unwrap();

        git(&repo, &["init", "-q"]);
        git(&repo, &["config", "user.email", "test@example.com"]);
        git(&repo, &["config", "user.name", "Test"]);
        git(&repo, &["add", "crates/lib.rs", "data/presets/p.json"]);
        git(&repo, &["commit", "-q", "-m", "init"]);

        let clean = resolve_git_rev(&repo);
        assert_eq!(clean.len(), 12, "expected 12-char sha, got {clean:?}");
        assert!(!clean.ends_with("-dirty"));

        // Untracked files under crates/ and tracked changes outside crates/ must not mark dirty.
        fs::write(repo.join("crates/untracked.rs"), "// tmp\n").unwrap();
        fs::write(repo.join("data/presets/p.json"), "{\"x\":1}\n").unwrap();
        assert_eq!(resolve_git_rev(&repo), clean);

        // Tracked modification under crates/ must append -dirty.
        fs::write(repo.join("crates/lib.rs"), "pub fn v() -> u32 { 2 }\n").unwrap();
        assert_eq!(resolve_git_rev(&repo), format!("{clean}-dirty"));

        let _ = fs::remove_dir_all(&repo);
    }
}
