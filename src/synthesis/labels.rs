//! The executable's 118-field SingerLabelWriter format (140f5be40).
use anyhow::{Context, Result, ensure};
use regex::Regex;
use std::sync::OnceLock;

pub(super) const TEMPLATE: &str = "*@*^*-*+*=*_*%*^*_*~*-*!*[*$*]*/A:*-*-*@*~*/B:*_*_*@*|*/C:*+*+*@*&*/D:*!*#*$*%*|*&*;*-*/E:*]*^*=*~*!*@*#*+*]*$*|*[*&*]*=*^*~*#*_*;*$*&*%*[*|*]*-*^*+*~*=*@*$*!*%*#*|*|*-*&*&*+*[*;*]*;*~*~*^*^*@*[*#*=*!*~*+*!*^*/F:*#*#*-*$*$*+*%*;*/G:*_*/H:*_*/I:*_*/J:*~*@*";

pub(super) fn render(fields: &[String]) -> Result<String> {
    ensure!(fields.len() == 118, "Singer label requires 118 fields");
    let mut output = String::new();
    for (i, part) in TEMPLATE.split('*').enumerate() {
        if i > 0 {
            output.push_str(&fields[i - 1]);
        }
        output.push_str(part);
    }
    Ok(output)
}

pub(super) fn parse(label: &str) -> Result<Vec<&str>> {
    static PARSER: OnceLock<Regex> = OnceLock::new();
    let regex = PARSER.get_or_init(|| {
        Regex::new(&format!(
            "^{}$",
            TEMPLATE
                .split('*')
                .map(regex::escape)
                .collect::<Vec<_>>()
                .join("(.*?)")
        ))
        .unwrap()
    });
    let captures = regex
        .captures(label)
        .context("label does not match Singer 118-field format")?;
    Ok((1..=118)
        .map(|i| captures.get(i).unwrap().as_str())
        .collect())
}

pub(super) fn numeric_field(pattern: &str) -> Result<usize> {
    let decoded = pattern.replace("%%", "%");
    let (before, after) = decoded
        .split_once("%d")
        .context("numeric placeholder missing")?;
    let prefix = before.trim_start_matches('*');
    ensure!(!prefix.contains('*'), "unsupported numeric prefix");
    let suffix = after.split('*').next().unwrap_or("");
    let delimiters: Vec<&str> = TEMPLATE.split('*').collect();
    let indices: Vec<usize> = (0..118)
        .filter(|&i| {
            (if prefix.is_empty() {
                i == 0
            } else {
                delimiters[i].ends_with(prefix)
            }) && (if suffix.is_empty() {
                i == 117
            } else {
                delimiters[i + 1].starts_with(suffix)
            })
        })
        .collect();
    ensure!(
        indices.len() == 1,
        "numeric pattern {pattern} selects {} fields",
        indices.len()
    );
    Ok(indices[0])
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn fields_roundtrip_and_numeric_delimiters_disambiguate() {
        let fields: Vec<String> = (0..118).map(|i| i.to_string()).collect();
        let label = render(&fields).unwrap();
        assert_eq!(parse(&label).unwrap(), fields);
        assert_eq!(numeric_field("*%%%d|*").unwrap(), 35);
        assert_eq!(numeric_field("*_%d/H:*").unwrap(), 110);
        assert_eq!(numeric_field("*@%d").unwrap(), 117);
    }
}
