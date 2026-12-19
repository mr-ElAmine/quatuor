/// Declares the error codes of one owner: one `ErrorCode` constant per name, owned by the calling module.
///
/// `ALL` lists them for the registry test, the only reader of the list.
macro_rules! error_codes {
    ($($name:ident),+ $(,)?) => {
        $(
            pub const $name: $crate::domain::app_error::error_code_types::ErrorCode =
                $crate::domain::app_error::error_code_types::ErrorCode { name: stringify!($name), owner: module_path!() };
        )+

        #[cfg(test)]
        pub const ALL: &[$crate::domain::app_error::error_code_types::ErrorCode] = &[$($name),+];
    };
}

pub(crate) use error_codes;
