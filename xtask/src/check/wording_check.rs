use std::collections::BTreeMap;
use std::collections::BTreeSet;
use std::fmt::Write;

use sha2::Digest;
use sha2::Sha256;

use crate::check::check_error_extension::OrFail;
use crate::check::check_error_types::CheckError;
use crate::check::check_interface::CheckInterface;
use crate::check::workspace_types::Workspace;

/// No file and no commit message of the branch names a word whose hash is listed (§12.3, D7).
pub struct WordingCheck;

/// The banned hashes, and the verdict of every word already hashed.
pub struct WordJudge {
    banned: BTreeSet<String>,
    verdicts: BTreeMap<String, bool>,
}

impl WordJudge {
    /// A judge for the hashes of a hash list, one per line.
    pub fn new(hashes: &str) -> Self {
        let banned = hashes.lines().map(str::trim).filter(|line| !line.is_empty()).map(str::to_owned).collect();
        Self { banned, verdicts: BTreeMap::new() }
    }

    fn hash(word: &str) -> Result<String, CheckError> {
        let mut text = String::new();
        for byte in Sha256::digest(word.as_bytes()) {
            write!(text, "{byte:02x}").or_fail(|| String::from("cannot format a hash"))?;
        }
        Ok(text)
    }

    /// The banned words of a text, lowercased; a word is a run of letters and digits.
    pub fn banned_words(&mut self, text: &str) -> Result<Vec<String>, CheckError> {
        let mut found = Vec::new();
        for word in text.split(|c: char| !c.is_alphanumeric()).filter(|word| !word.is_empty()) {
            let word = word.to_lowercase();
            let banned = if let Some(&banned) = self.verdicts.get(&word) {
                banned
            } else {
                let banned = self.banned.contains(&Self::hash(&word)?);
                self.verdicts.insert(word.clone(), banned);
                banned
            };
            if banned {
                found.push(word);
            }
        }
        Ok(found)
    }
}

impl WordingCheck {
    const HASHES_PATH: &str = "xtask/wording-hashes.txt";

    /// The commits of this branch that `main` does not have yet.
    const COMMITS: &str = "main..HEAD";
}

impl CheckInterface for WordingCheck {
    fn name(&self) -> &'static str {
        "wording"
    }

    fn run(&self, workspace: &Workspace) -> Result<Vec<String>, CheckError> {
        let mut judge = WordJudge::new(&workspace.read(Self::HASHES_PATH)?);
        let mut findings = Vec::new();
        for path in workspace.files()? {
            if let Some(text) = workspace.text(&path)? {
                for (index, line) in text.lines().enumerate() {
                    for word in judge.banned_words(line)? {
                        findings.push(format!("{}:{}: {word}", path.display(), index + 1));
                    }
                }
            }
        }
        let log = workspace.run("git", &["log", "-z", "--format=%h%n%B", Self::COMMITS])?;
        if !log.success() {
            return Err(CheckError::new(format!("cannot read the commit messages of {}:\n{}", Self::COMMITS, log.printed())));
        }
        for record in log.stdout().split('\0') {
            let (commit, message) = record.split_once('\n').unwrap_or((record, ""));
            for word in judge.banned_words(message)? {
                findings.push(format!("commit {}: {word}", commit.trim()));
            }
        }
        if findings.is_empty() {
            return Ok(Vec::new());
        }
        Err(CheckError::new(format!(
            "{}\nfix: reword. Nothing in the repository or its commit messages may name a coding tool or its vendor (D7).",
            findings.join("\n")
        )))
    }
}
