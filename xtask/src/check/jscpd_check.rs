use serde::Deserialize;

use crate::check::check_constants::BUILD_DIRECTORY;
use crate::check::check_constants::JSCPD;
use crate::check::check_error_extension::OrFail;
use crate::check::check_error_types::CheckError;
use crate::check::check_interface::CheckInterface;
use crate::check::workspace_types::Workspace;

/// Every clone in the report fails the check.
pub struct JscpdCheck;

/// The part of jscpd's JSON report the check reads.
#[derive(Deserialize)]
pub struct JscpdReport {
    duplicates: Vec<JscpdClone>,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct JscpdClone {
    first_file: JscpdSide,
    second_file: JscpdSide,
}

#[derive(Deserialize)]
struct JscpdSide {
    name: String,
    start: usize,
    end: usize,
}

impl JscpdCheck {
    const REPORT_DIRECTORY: &str = "jscpd";

    const REPORT_FILE: &str = "jscpd-report.json";
}

impl JscpdReport {
    pub fn duplicates(&self) -> &[JscpdClone] {
        &self.duplicates
    }
}

impl JscpdClone {
    pub fn describe(&self) -> String {
        let (first, second) = (&self.first_file, &self.second_file);
        format!("{}:{}-{} and {}:{}-{}", first.name, first.start, first.end, second.name, second.start, second.end)
    }
}

impl CheckInterface for JscpdCheck {
    fn name(&self) -> &'static str {
        "jscpd"
    }

    fn run(&self, workspace: &Workspace) -> Result<Vec<String>, CheckError> {
        let output_directory = format!("{BUILD_DIRECTORY}/{}", Self::REPORT_DIRECTORY);
        let output = workspace.run(workspace.tool(JSCPD), &["--config", ".jscpd.json", "--reporters", "json", "--output", &output_directory])?;
        if !output.success() {
            return Err(CheckError::new(format!("jscpd failed:\n{}", output.printed())));
        }
        let report_path = format!("{output_directory}/{}", Self::REPORT_FILE);
        let report: JscpdReport = serde_json::from_str(&workspace.read(&report_path)?).or_fail(|| format!("{report_path} is invalid"))?;
        let refused = report.duplicates();
        if refused.is_empty() {
            return Ok(Vec::new());
        }
        let described: Vec<String> = refused.iter().map(JscpdClone::describe).collect();
        Err(CheckError::new(format!("{}\nfix: one owner exposes the code and the other places use it.", described.join("\n"))))
    }
}
