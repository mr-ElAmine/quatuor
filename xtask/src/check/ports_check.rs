use std::collections::BTreeMap;

use syn::Attribute;
use syn::Item;
use syn::ItemImpl;
use syn::ItemTrait;
use syn::Macro;
use syn::Meta;
use syn::visit;
use syn::visit::Visit;

use crate::check::check_error_types::CheckError;
use crate::check::check_interface::CheckInterface;
use crate::check::rust_source_types::RustSource;
use crate::check::workspace_types::Workspace;

/// Every trait of `domain/interface/` has at least two implementations in the crate (§12.5).
pub struct PortsCheck;

/// Implementations per trait name: `impl … for`, `mock!` blocks and `automock` attributes.
#[derive(Default)]
struct ImplCounter {
    counts: BTreeMap<String, usize>,
}

impl ImplCounter {
    fn count(&mut self, name: String) {
        *self.counts.entry(name).or_default() += 1;
    }

    fn is_automock(attr: &Attribute) -> bool {
        if attr.path().segments.last().is_some_and(|segment| segment.ident == "automock") {
            return true;
        }
        if let Meta::List(list) = &attr.meta
            && attr.path().is_ident("cfg_attr")
        {
            return list.tokens.to_string().split_whitespace().any(|word| word == "automock");
        }
        false
    }

    /// In a `mock!` body, every name between `impl` and its `{` counts once: the trait is one of them.
    fn count_mock(&mut self, body: &str) {
        let mut in_header = false;
        for word in body.split_whitespace() {
            if word == "impl" {
                in_header = true;
            } else if word == "{" {
                in_header = false;
            } else if in_header {
                self.count(word.to_owned());
            }
        }
    }
}

impl<'ast> Visit<'ast> for ImplCounter {
    fn visit_item_impl(&mut self, item: &'ast ItemImpl) {
        if let Some((path, _)) = &item.trait_
            && let Some(segment) = path.segments.last()
        {
            self.count(segment.ident.to_string());
        }
        visit::visit_item_impl(self, item);
    }

    fn visit_item_trait(&mut self, item: &'ast ItemTrait) {
        if item.attrs.iter().any(Self::is_automock) {
            self.count(item.ident.to_string());
        }
        visit::visit_item_trait(self, item);
    }

    fn visit_macro(&mut self, mac: &'ast Macro) {
        if mac.path.segments.last().is_some_and(|segment| segment.ident == "mock") {
            self.count_mock(&mac.tokens.to_string());
        }
        visit::visit_macro(self, mac);
    }
}

impl PortsCheck {
    const PORTS: &str = "src/domain/interface/";

    /// The ports of `domain/interface/` with fewer than two implementations among the sources.
    pub fn findings(sources: &[RustSource]) -> Vec<String> {
        let mut counter = ImplCounter::default();
        for source in sources {
            counter.visit_file(source.file());
        }
        let mut findings = Vec::new();
        for source in sources.iter().filter(|source| source.path().starts_with(Self::PORTS)) {
            for item in &source.file().items {
                if let Item::Trait(item) = item {
                    let count = counter.counts.get(&item.ident.to_string()).copied().unwrap_or_default();
                    if count < 2 {
                        findings.push(format!("{}: `{}` has {count} implementation(s)", source.path().display(), item.ident));
                    }
                }
            }
        }
        findings
    }
}

impl CheckInterface for PortsCheck {
    fn name(&self) -> &'static str {
        "ports"
    }

    fn run(&self, workspace: &Workspace) -> Result<Vec<String>, CheckError> {
        let findings = Self::findings(&RustSource::load_all(workspace)?);
        if findings.is_empty() {
            return Ok(Vec::new());
        }
        Err(CheckError::new(format!(
            "{}\nfix: a port needs two implementations (the real one and a double); otherwise use the concrete type.",
            findings.join("\n")
        )))
    }
}
