use std::path::Path;
use std::path::PathBuf;

use pulldown_cmark::Event;
use pulldown_cmark::Parser;
use pulldown_cmark::Tag;

use crate::check::check_error_types::CheckError;
use crate::check::check_interface::CheckInterface;
use crate::check::workspace_types::Workspace;

/// Every relative link of the docs, `AGENTS.md` and `README.md` resolves (§12.5).
pub struct LinksCheck;

impl LinksCheck {
    const PAGES: [&str; 2] = ["AGENTS.md", "README.md"];

    const DOCS: &str = "docs";

    /// The file a link points to, or `None` for a web address or an anchor in the same page.
    pub fn target(page: &Path, destination: &str) -> Option<PathBuf> {
        if destination.contains("://") || destination.starts_with("mailto:") || destination.starts_with('#') {
            return None;
        }
        let file = destination.split(['#', '?']).next().unwrap_or_default();
        let folder = page.parent().unwrap_or_else(|| Path::new(""));
        Some(match file.strip_prefix('/') {
            Some(from_root) => PathBuf::from(from_root),
            None => folder.join(file),
        })
    }
}

impl CheckInterface for LinksCheck {
    fn name(&self) -> &'static str {
        "links"
    }

    fn run(&self, workspace: &Workspace) -> Result<Vec<String>, CheckError> {
        let mut pages = workspace.files_in(Self::DOCS, "md")?;
        pages.extend(Self::PAGES.iter().map(PathBuf::from).filter(|page| workspace.path(page).is_file()));
        let mut findings = Vec::new();
        for page in &pages {
            for event in Parser::new(&workspace.read(page)?) {
                if let Event::Start(Tag::Link { dest_url, .. } | Tag::Image { dest_url, .. }) = event
                    && let Some(target) = Self::target(page, &dest_url)
                    && !workspace.path(&target).exists()
                {
                    findings.push(format!("{}: {dest_url}", page.display()));
                }
            }
        }
        if findings.is_empty() {
            return Ok(Vec::new());
        }
        Err(CheckError::new(format!("{}\nfix: point each link at an existing file, relative to its page.", findings.join("\n"))))
    }
}
