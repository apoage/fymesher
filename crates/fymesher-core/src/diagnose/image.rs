//! Texture size and format from an image file's header (no decoding): PNG (IHDR), JPEG (first SOFn marker), WebP
//! (VP8 / VP8L / VP8X), KTX2 (pixelWidth / pixelHeight); anything else is reported by its MIME type or extension with
//! no size.

/// (format, width, height) from the first bytes of an image; None when the header is not recognised.
pub fn sniff(b: &[u8]) -> Option<(&'static str, u32, u32)> {
    let be32 = |o: usize| b.get(o..o + 4).map(|s| u32::from_be_bytes([s[0], s[1], s[2], s[3]]));
    let le32 = |o: usize| b.get(o..o + 4).map(|s| u32::from_le_bytes([s[0], s[1], s[2], s[3]]));
    if b.starts_with(&[0x89, b'P', b'N', b'G', 0x0d, 0x0a, 0x1a, 0x0a]) {
        return Some(("png", be32(16)?, be32(20)?));
    }
    if b.starts_with(&[0xff, 0xd8]) {
        let mut i = 2usize;
        while i + 4 <= b.len() {
            if b[i] != 0xff {
                i += 1;
                continue;
            }
            let m = b[i + 1];
            if m == 0xff {
                i += 1;
                continue;
            }
            if m == 0xd8 || m == 0x01 || (0xd0..=0xd7).contains(&m) {
                i += 2;
                continue;
            }
            let len = u16::from_be_bytes([b[i + 2], b[i + 3]]) as usize;
            if (0xc0..=0xcf).contains(&m) && m != 0xc4 && m != 0xc8 && m != 0xcc {
                let h = u16::from_be_bytes([*b.get(i + 5)?, *b.get(i + 6)?]) as u32;
                let w = u16::from_be_bytes([*b.get(i + 7)?, *b.get(i + 8)?]) as u32;
                return Some(("jpeg", w, h));
            }
            if len < 2 {
                return None;
            }
            i += 2 + len;
        }
        return None;
    }
    if b.len() >= 30 && &b[0..4] == b"RIFF" && &b[8..12] == b"WEBP" {
        let u24 = |o: usize| (b[o] as u32) | ((b[o + 1] as u32) << 8) | ((b[o + 2] as u32) << 16);
        return match &b[12..16] {
            b"VP8 " => Some(("webp", (u16::from_le_bytes([b[26], b[27]]) & 0x3fff) as u32, (u16::from_le_bytes([b[28], b[29]]) & 0x3fff) as u32)),
            b"VP8L" => {
                let (b0, b1, b2, b3) = (b[21] as u32, b[22] as u32, b[23] as u32, b[24] as u32);
                Some(("webp", 1 + (b0 | ((b1 & 0x3f) << 8)), 1 + ((b1 >> 6) | (b2 << 2) | ((b3 & 0x0f) << 10))))
            }
            b"VP8X" => Some(("webp", 1 + u24(24), 1 + u24(27))),
            _ => None,
        };
    }
    if b.starts_with(&[0xab, b'K', b'T', b'X', b' ', b'2', b'0', 0xbb]) {
        return Some(("ktx2", le32(20)?, le32(24)?));
    }
    None
}

/// The first `max` bytes of a file (enough for every header above except a JPEG with very large leading segments).
pub fn head_of_file(p: &std::path::Path, max: usize) -> Option<Vec<u8>> {
    use std::io::Read;
    let f = std::fs::File::open(p).ok()?;
    let mut buf = Vec::new();
    f.take(max as u64).read_to_end(&mut buf).ok()?;
    Some(buf)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn png_header() {
        let mut b = vec![0x89, b'P', b'N', b'G', 0x0d, 0x0a, 0x1a, 0x0a, 0, 0, 0, 13, b'I', b'H', b'D', b'R'];
        b.extend_from_slice(&2048u32.to_be_bytes());
        b.extend_from_slice(&1024u32.to_be_bytes());
        assert_eq!(sniff(&b), Some(("png", 2048, 1024)));
    }

    #[test]
    fn jpeg_header() {
        // SOI, APP0 (len 4: 2 payload bytes), SOF0 (len 17): precision 8, height 300, width 400
        let b = [0xff, 0xd8, 0xff, 0xe0, 0x00, 0x04, 0x00, 0x00, 0xff, 0xc0, 0x00, 0x11, 0x08, 0x01, 0x2c, 0x01, 0x90, 0x03];
        assert_eq!(sniff(&b), Some(("jpeg", 400, 300)));
        assert_eq!(sniff(b"not an image"), None);
    }
}
