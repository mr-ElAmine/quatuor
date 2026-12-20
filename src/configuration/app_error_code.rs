use crate::application::application_error_code;
use crate::domain::app_error::error_code_types::ErrorCode;
use crate::entrypoints::entrypoints_error_code;
use crate::infrastructure::infrastructure_error_code;

/// The one registry: the codes of every layer, owner by owner.
pub const LAYERS: &[&[&[ErrorCode]]] = &[application_error_code::OWNERS, infrastructure_error_code::OWNERS, entrypoints_error_code::OWNERS];
