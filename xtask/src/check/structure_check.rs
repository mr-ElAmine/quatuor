use std::collections::BTreeMap;
use std::collections::BTreeSet;
use std::path::Path;
use std::path::PathBuf;

use syn::Fields;
use syn::Ident;
use syn::Item;
use syn::ItemImpl;
use syn::Type;
use syn::visit::Visit;

use crate::check::check_error_types::CheckError;
use crate::check::check_interface::CheckInterface;
use crate::check::rust_source_types::RustSource;
use crate::check::workspace_types::Workspace;

/// File names, roles and layers of `src/` (§3.1, §12.5); `src/legacy/` is skipped until S17.
pub struct StructureCheck;

/// Every identifier of a file, macro bodies aside.
#[derive(Default)]
struct IdentCollector {
    idents: BTreeSet<String>,
}

impl<'ast> Visit<'ast> for IdentCollector {
    fn visit_ident(&mut self, ident: &'ast Ident) {
        self.idents.insert(ident.to_string());
    }
}

impl StructureCheck {
    /// The closed list of roles: the file-name suffix, and the folder the file must sit in (`None`: any layer).
    const ROLES: [(&str, Option<&str>); 20] = [
        ("_types", None),
        ("_constants", None),
        ("_error_code", None),
        ("_interface", Some("/src/domain/interface/")),
        ("_extension", Some("/src/domain/app_error/")),
        ("_macro", Some("/src/domain/")),
        ("_infrastructure", Some("/src/infrastructure/")),
        ("_service", Some("/src/application/services/")),
        ("_use_case", Some("/src/application/usecases/")),
        ("_schema", Some("/validation/")),
        ("_entrypoint", Some("/src/entrypoints/")),
        ("_route", Some("/src/entrypoints/api/routes/")),
        ("_block", Some("/blocks/")),
        ("_container", Some("/src/configuration/container/")),
        ("_unit_test", Some("/test/")),
        ("_integration_test", Some("/test/")),
        ("_live_test", Some("/test/")),
        ("_mock", Some("/test/")),
        ("_fixture", Some("/test/")),
        ("_factory", Some("/test/")),
    ];

    /// Roles whose file is named after its main type.
    const NAMED_ROLES: [&str; 4] = ["_service", "_use_case", "_entrypoint", "_route"];

    const CRATE_ROOT: &str = "src/main.rs";

    /// The one registry of error codes; it lists the layer aggregators.
    const REGISTRY: &str = "src/configuration/app_error_code.rs";

    /// A type split over `blocks/`: its `_block.rs` files implement the type of the folder above.
    const BLOCKS: &str = "blocks";

    const BLOCK_ROLE: &str = "_block";

    const TEST: &str = "test";

    fn upper_camel(stem: &str) -> String {
        let mut name = String::new();
        for part in stem.split('_') {
            let mut chars = part.chars();
            if let Some(first) = chars.next() {
                name.extend(first.to_uppercase());
                name.push_str(chars.as_str());
            }
        }
        name
    }

    fn declared_name(item: &Item) -> Option<String> {
        if let Item::Struct(item) = item {
            return Some(item.ident.to_string());
        }
        if let Item::Enum(item) = item {
            return Some(item.ident.to_string());
        }
        if let Item::Union(item) = item {
            return Some(item.ident.to_string());
        }
        None
    }

    fn type_name(ty: &Type) -> Option<String> {
        if let Type::Path(path) = ty {
            return path.path.segments.last().map(|segment| segment.ident.to_string());
        }
        None
    }

    /// Every structure problem of the non-legacy sources.
    pub fn findings(sources: &[&RustSource]) -> Vec<String> {
        let mut findings = Vec::new();
        for source in sources {
            if source.path() != Path::new(Self::CRATE_ROOT) && source.stem() != "mod" {
                Self::check_role(source, &mut findings);
            }
        }
        let declared = Self::declared(sources);
        Self::check_impls(sources, &declared, &mut findings);
        let services: Vec<_> = sources.iter().copied().filter(|source| source.stem().ends_with("_service")).collect();
        Self::check_blocks(sources, &Self::declared(&services), &mut findings);
        Self::check_error_codes(sources, &mut findings);
        Self::check_test_folders(sources, &mut findings);
        findings
    }

    /// The role suffix, the folder and the main type of one file.
    fn check_role(source: &RustSource, findings: &mut Vec<String>) {
        let stem = source.stem();
        let place = source.path().display();
        let Some(&(suffix, folder)) = Self::ROLES.iter().find(|(suffix, _)| stem.ends_with(suffix)) else {
            findings.push(format!("{place}: the file name ends with no role of §3.1 (`_types`, `_service`, …)"));
            return;
        };
        let anchored = format!("/{place}");
        if let Some(folder) = folder
            && !anchored.contains(folder)
        {
            findings.push(format!("{place}: a `{suffix}.rs` file belongs under `{folder}`"));
        }
        if Self::NAMED_ROLES.contains(&suffix) {
            let expected = Self::upper_camel(&stem);
            if !source.file().items.iter().any(|item| Self::declared_name(item).is_some_and(|name| name == expected)) {
                findings.push(format!("{place}: the file's main type must be named `{expected}`"));
            }
        }
        if suffix == "_service" {
            for item in &source.file().items {
                if let Item::Struct(owner) = item {
                    for field in &owner.fields {
                        let visible = match &field.vis {
                            syn::Visibility::Inherited => false,
                            syn::Visibility::Restricted(scope) => !scope.path.is_ident("super"),
                            syn::Visibility::Public(_) => true,
                        };
                        if visible {
                            findings.push(format!("{place}: service fields must be private or `pub(super)`"));
                        }
                    }
                }
            }
        }
        if suffix == "_interface" && source.file().items.iter().any(|item| !matches!(item, Item::Use(_) | Item::Trait(_))) {
            findings.push(format!("{place}: an interface file holds traits only"));
        }
    }

    /// The folders where each struct, enum or union is declared.
    fn declared<'s>(sources: &[&'s RustSource]) -> BTreeMap<String, BTreeSet<&'s Path>> {
        let mut declared: BTreeMap<String, BTreeSet<&Path>> = BTreeMap::new();
        for source in sources {
            for item in &source.file().items {
                if let Some(name) = Self::declared_name(item) {
                    declared.entry(name).or_default().insert(source.folder());
                }
            }
        }
        declared
    }

    /// `impl` blocks outside their type's folder, and unit structs with no trait impl. A `_block.rs` file is
    /// `check_blocks`'s.
    fn check_impls(sources: &[&RustSource], declared: &BTreeMap<String, BTreeSet<&Path>>, findings: &mut Vec<String>) {
        let mut implemented = BTreeSet::new();
        for source in sources {
            for item in &source.file().items {
                if let Item::Impl(item) = item
                    && item.trait_.is_some()
                    && let Some(name) = Self::type_name(&item.self_ty)
                {
                    implemented.insert(name);
                }
            }
        }
        for source in sources.iter().filter(|source| !source.stem().ends_with(Self::BLOCK_ROLE)) {
            let folder = source.folder();
            for item in &source.file().items {
                if let Item::Impl(item) = item
                    && let Some(name) = Self::type_name(&item.self_ty)
                    && let Some(folders) = declared.get(&name)
                    && !folders.contains(folder)
                {
                    findings.push(format!("{}: `impl` of `{name}` outside its own folder", source.path().display()));
                }
                if let Item::Struct(item) = item
                    && matches!(item.fields, Fields::Unit)
                    && !implemented.contains(&item.ident.to_string())
                {
                    findings.push(format!("{}: unit struct `{}` implements no trait", source.path().display(), item.ident));
                }
            }
        }
    }

    /// A `_block.rs` file holds only `use` items and inherent `impl` blocks of a service declared in the folder above its
    /// `blocks/`.
    fn check_blocks(sources: &[&RustSource], declared: &BTreeMap<String, BTreeSet<&Path>>, findings: &mut Vec<String>) {
        for source in sources.iter().filter(|source| source.stem().ends_with(Self::BLOCK_ROLE)) {
            let place = source.path().display();
            let owner = source.folder().parent().filter(|_| source.folder().ends_with(Self::BLOCKS));
            for item in &source.file().items {
                if matches!(item, Item::Use(_)) {
                    continue;
                }
                let Item::Impl(item @ ItemImpl { trait_: None, .. }) = item else {
                    findings.push(format!("{place}: a block file holds only `use` items and inherent `impl` blocks"));
                    continue;
                };
                let name = Self::type_name(&item.self_ty).unwrap_or_default();
                if !declared.get(&name).is_some_and(|folders| owner.is_some_and(|owner| folders.contains(owner))) {
                    findings.push(format!("{place}: `impl` of `{name}`, which the folder above `blocks/` does not declare"));
                }
            }
        }
    }

    /// Every `_error_code.rs` file is listed by its layer's aggregator.
    fn check_error_codes(sources: &[&RustSource], findings: &mut Vec<String>) {
        for source in sources.iter().filter(|source| source.stem().ends_with("_error_code")) {
            let Some(layer) = source.path().iter().nth(1).map(|layer| layer.to_string_lossy()) else {
                continue;
            };
            let aggregator = PathBuf::from(format!("src/{layer}/{layer}_error_code.rs"));
            if source.path() == aggregator || source.path() == Path::new(Self::REGISTRY) {
                continue;
            }
            let Some(listing) = sources.iter().find(|candidate| candidate.path() == aggregator) else {
                findings.push(format!("{}: its layer has no aggregator {}", source.path().display(), aggregator.display()));
                continue;
            };
            let mut collector = IdentCollector::default();
            collector.visit_file(listing.file());
            if !collector.idents.contains(&source.stem()) {
                findings.push(format!("{}: missing from {}", source.path().display(), aggregator.display()));
            }
        }
    }

    /// Every `test/` folder is declared `#[cfg(test)] mod test;` by its parent module.
    fn check_test_folders(sources: &[&RustSource], findings: &mut Vec<String>) {
        let folders: BTreeSet<&Path> = sources.iter().flat_map(|source| source.path().ancestors()).filter(|folder| folder.ends_with(Self::TEST)).collect();
        for folder in folders {
            let parent = folder.parent().unwrap_or_else(|| Path::new(""));
            let module = if parent == Path::new("src") { PathBuf::from(Self::CRATE_ROOT) } else { parent.join("mod.rs") };
            let declared = sources.iter().find(|source| source.path() == module).is_some_and(|source| {
                source.file().items.iter().any(|item| {
                    if let Item::Mod(item) = item {
                        return item.ident == Self::TEST
                            && item.attrs.iter().any(|attr| attr.path().is_ident("cfg") && attr.parse_args::<Ident>().is_ok_and(|ident| ident == Self::TEST));
                    }
                    false
                })
            });
            if !declared {
                findings.push(format!("{}: not declared `#[cfg(test)] mod test;` in {}", folder.display(), module.display()));
            }
        }
    }
}

impl CheckInterface for StructureCheck {
    fn name(&self) -> &'static str {
        "structure"
    }

    fn run(&self, workspace: &Workspace) -> Result<Vec<String>, CheckError> {
        let all = RustSource::load_all(workspace)?;
        let sources: Vec<&RustSource> = all.iter().filter(|source| !source.is_legacy()).collect();
        let findings = Self::findings(&sources);
        if findings.is_empty() {
            return Ok(Vec::new());
        }
        Err(CheckError::new(format!("{}\nfix: follow docs/standards/arbre-et-noms.md (names, roles and folders).", findings.join("\n"))))
    }
}
