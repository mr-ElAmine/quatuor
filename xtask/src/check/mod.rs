pub mod check_command;
pub mod check_constants;
pub mod check_error_extension;
pub mod check_error_types;
pub mod workspace_types;

mod check_interface;
mod clang_format_check;
mod jscpd_check;
mod links_check;
mod pins_check;
mod ports_check;
mod rule_scope_check;
mod rust_source_types;
mod strict_clippy_check;
mod structure_check;
mod suppression_check;
mod tool_check;
mod toolchain_check;
mod tools_types;
mod wording_check;

#[cfg(test)]
mod test;
