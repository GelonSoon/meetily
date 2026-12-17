//! Name only newly finalized, automatically titled recordings. No LLM call.
use super::audio_processing::sanitize_filename;
use super::recording_saver::TranscriptSegment;
use chrono::NaiveDateTime;
use std::path::Path;

fn topic(text: &str) -> Option<String> {
    const CUES: &[&str] = &[
        "今天的主题是",
        "今天的议题是",
        "今天主要讨论",
        "今天讨论",
        "今天我们讨论",
        "这次主要讨论",
        "今天主要聊",
        "我们来讨论",
        "讨论一下",
        "确认一下",
        "复盘一下",
        "the topic is ",
        "today we discuss ",
        "let's discuss ",
        "agenda for today is ",
    ];
    let mut fallback = None;
    for clause in text.split(['\n', '。', '！', '？', '，', '；', '：', ',', ';', '?', '!']) {
        let clause = clause.trim().trim_end_matches('.');
        let lower = clause.to_ascii_lowercase();
        let cue = CUES
            .iter()
            .find_map(|cue| lower.find(cue).map(|at| at + cue.len()));
        let phrase = clause[cue.unwrap_or(0)..]
            .trim()
            .trim_matches(['「', '」', '“', '”']);
        let len = phrase.chars().count();
        if !(4..=50).contains(&len)
            || phrase.contains(['/', '\\', '@', ':', '<', '>', '|'])
            || phrase.contains("密码")
            || phrase.contains("密钥")
            || phrase.contains("验证码")
            || phrase.chars().filter(char::is_ascii_digit).count() > 4
            || phrase.starts_with('.')
            || phrase.chars().any(char::is_control)
        {
            continue;
        }
        let title = sanitize_filename(phrase);
        if cue.is_some() {
            return Some(title);
        }
        if fallback.is_none()
            && [
                "方案", "评审", "复盘", "进度", "需求", "安排", "规划", "计划", "讨论", "例会",
                "改造", "优化",
            ]
            .iter()
            .any(|suffix| phrase.ends_with(suffix))
        {
            fallback = Some(title);
        }
    }
    fallback
}

pub(super) fn suggested_title(default: &str, turns: &[TranscriptSegment]) -> Option<String> {
    let date = default.strip_prefix("Meeting ")?;
    NaiveDateTime::parse_from_str(date, "%d_%m_%y_%H_%M_%S")
        .or_else(|_| NaiveDateTime::parse_from_str(date, "%Y-%m-%d_%H-%M-%S"))
        .ok()?;
    let opening = turns
        .iter()
        .filter(|t| t.speaker.is_some())
        .take(12)
        .map(|t| t.text.as_str())
        .collect::<Vec<_>>()
        .join("\n");
    topic(&opening)
}

/// Keep the timestamp suffix and the standard layout. A collision or an
/// unavailable volume leaves the original recording in place.
pub(super) fn rename_recording(
    folder: &Path,
    default: &str,
    title: &str,
) -> Option<std::path::PathBuf> {
    let suffix = folder
        .file_name()?
        .to_str()?
        .strip_prefix(default)?
        .strip_prefix('_')?;
    NaiveDateTime::parse_from_str(suffix, "%Y-%m-%d_%H-%M").ok()?;
    let target = folder.with_file_name(format!("{title}_{suffix}"));
    let original = folder.join("audio.mp4");
    let filename = format!("{title}_{suffix}.mp4");
    if !original.symlink_metadata().ok()?.is_file()
        || !folder.symlink_metadata().ok()?.is_dir()
        || target.try_exists().ok()?
        || folder.join(&filename).try_exists().ok()?
    {
        return None;
    }
    std::fs::rename(folder, &target).ok()?;
    let audio = target.join("audio.mp4");
    let named = target.join(filename);
    // A filesystem can allow renaming the folder but reject the filename.
    // Always report the path that actually exists.
    Some(if std::fs::rename(&audio, &named).is_ok() {
        named
    } else {
        audio
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn names_are_conservative() {
        assert_eq!(
            topic("大家好。今天是周四，我们先确认一下下周的上线安排。").as_deref(),
            Some("下周的上线安排")
        );
        assert_eq!(
            topic("Let's discuss Rate Limit Changes.").as_deref(),
            Some("Rate Limit Changes")
        );
        assert_eq!(
            topic("收到。今天的主题是../隐私路径。今天讨论密码和验证码。"),
            None
        );
        assert_eq!(topic("今天是十二月十七日，大家好。"), None);
    }

    #[test]
    fn never_replace_another_recording() {
        let tmp = tempfile::tempdir().unwrap();
        let folder = tmp
            .path()
            .join("Meeting 17_12_26_15_51_22_2026-12-17_07-51");
        let default = "Meeting 17_12_26_15_51_22";
        std::fs::create_dir(&folder).unwrap();
        std::fs::write(folder.join("audio.mp4"), b"sample").unwrap();
        std::fs::create_dir(tmp.path().join("系统评审_2026-12-17_07-51")).unwrap();
        assert!(rename_recording(&folder, default, "系统评审").is_none());
        let saved = rename_recording(&folder, default, "项目评审").unwrap();
        assert_eq!(saved.file_name().unwrap(), "项目评审_2026-12-17_07-51.mp4");
        assert_eq!(std::fs::read(saved).unwrap(), b"sample");
    }
}
