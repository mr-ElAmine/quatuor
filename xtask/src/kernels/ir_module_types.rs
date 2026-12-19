use std::collections::BTreeMap;
use std::collections::VecDeque;

use crate::check::check_error_extension::OrFail;
use crate::check::check_error_types::CheckError;

/// The LLVM IR text of one Metal source file, as `metal-opt -S` prints its `.air`, split into its top-level entities.
pub struct IrModule {
    /// `target datalayout` and `target triple`.
    header: Vec<String>,
    /// `%name` to its `type` line.
    types: BTreeMap<String, String>,
    /// `@name` (without `@`) to its line, for globals.
    globals: BTreeMap<String, String>,
    /// Function name to its `define` block.
    definitions: BTreeMap<String, String>,
    /// Function name to its `declare` line.
    declarations: BTreeMap<String, String>,
    /// Attribute group number to its `{ … }`.
    attributes: BTreeMap<u32, String>,
    /// Metadata node number to the text after `!N = `.
    metadata: BTreeMap<u32, String>,
    /// Named metadata, in file order: name (without `!`) to its `!{ … }`.
    named: Vec<(String, String)>,
    /// Kernel name to its `!air.kernel` node.
    kernels: BTreeMap<String, u32>,
}

/// One reference found while rewriting a text.
enum Reference {
    Global(String),
    Metadata(u32),
    Attribute(u32),
}

/// The renaming state of one kernel's closure: what is reached, and its canonical number.
struct Closure<'a> {
    module: &'a IrModule,
    kernel: &'a str,
    globals: BTreeMap<String, String>,
    metadata: BTreeMap<u32, usize>,
    attributes: BTreeMap<u32, usize>,
    types: BTreeMap<String, String>,
    entities: VecDeque<String>,
    nodes: VecDeque<u32>,
    pending_types: VecDeque<String>,
}

impl IrModule {
    /// Named metadata left out of every kernel: the kernel list (each kernel keeps its own entry) and the source path.
    const SKIPPED_NAMED: [&str; 3] = ["air.kernel", "air.source_file_name", "llvm.dbg.cu"];

    /// Global prefixes that keep their name: the Metal and LLVM intrinsics.
    const INTRINSICS: [&str; 2] = ["air.", "llvm."];

    pub fn parse(text: &str) -> Result<Self, CheckError> {
        let mut module = Self {
            header: Vec::new(),
            types: BTreeMap::new(),
            globals: BTreeMap::new(),
            definitions: BTreeMap::new(),
            declarations: BTreeMap::new(),
            attributes: BTreeMap::new(),
            metadata: BTreeMap::new(),
            named: Vec::new(),
            kernels: BTreeMap::new(),
        };
        let mut lines = text.lines().map(Self::uncommented);
        while let Some(line) = lines.next() {
            if line.starts_with("define ") {
                let mut block = line.clone();
                for body in lines.by_ref() {
                    block.push('\n');
                    block.push_str(&body);
                    if body == "}" {
                        break;
                    }
                }
                module.definitions.insert(Self::function_name(&line)?, block);
            } else if line.starts_with("declare ") {
                module.declarations.insert(Self::function_name(&line)?, line);
            } else if line.starts_with("target ") {
                module.header.push(line);
            } else if let Some(rest) = line.strip_prefix("attributes #") {
                let (number, group) = rest.split_once(" = ").or_fail(|| format!("unreadable attribute group `{line}`"))?;
                module.attributes.insert(number.parse().or_fail(|| format!("unreadable attribute group `{line}`"))?, group.to_owned());
            } else if let Some(rest) = line.strip_prefix('!') {
                let (name, value) = rest.split_once(" = ").or_fail(|| format!("unreadable metadata `{line}`"))?;
                match name.parse::<u32>() {
                    Ok(number) => {
                        module.metadata.insert(number, value.to_owned());
                    }
                    Err(_) => module.named.push((name.to_owned(), value.to_owned())),
                }
            } else if let Some(rest) = line.strip_prefix('@') {
                let name = Self::name_at(rest).or_fail(|| format!("unreadable global `{line}`"))?;
                module.globals.insert(name, line);
            } else if line.starts_with('%') && line.contains(" = type ") {
                let name = line.split_once(" = ").map(|(name, _)| name.to_owned()).or_fail(|| format!("unreadable type `{line}`"))?;
                module.types.insert(name, line);
            }
        }
        module.kernels = module.kernel_nodes()?;
        Ok(module)
    }

    /// The kernels of the module, sorted by name.
    pub fn kernels(&self) -> impl Iterator<Item = &str> {
        self.kernels.keys().map(String::as_str)
    }

    /// The normalized IR of one kernel: its body, the helper functions, globals and declarations it reaches, its kernel
    /// metadata, the module's flags and compile options, its metadata nodes and attribute groups, all renumbered in order
    /// of first use, then the named types it uses, renamed the same way. Comments, the module identifier and the source
    /// path are left out.
    pub fn canonical(&self, kernel: &str) -> Result<String, CheckError> {
        let node = *self.kernels.get(kernel).or_fail(|| format!("no kernel named {kernel}"))?;
        let mut closure = Closure::new(self, kernel);
        let mut entities = self.header.clone();
        entities.push(format!("kernel {kernel}"));
        closure.entities.push_back(kernel.to_owned());
        let mut kernel_entry = None;
        let mut named = Vec::new();
        let mut nodes = Vec::new();
        let mut types = Vec::new();
        loop {
            if let Some(name) = closure.entities.pop_front() {
                entities.push(closure.rewrite(self.entity(&name)?));
            } else if kernel_entry.is_none() {
                kernel_entry = Some(format!("!air.kernel entry = {}", closure.rewrite(&format!("!{node}"))));
                for (name, value) in self.named.iter().filter(|(name, _)| !Self::SKIPPED_NAMED.contains(&name.as_str())) {
                    named.push(format!("!{name} = {}", closure.rewrite(value)));
                }
            } else if let Some(number) = closure.nodes.pop_front() {
                let value = self.metadata.get(&number).or_fail(|| format!("metadata !{number} is not defined"))?;
                let canonical = closure.metadata[&number];
                nodes.push(format!("!{canonical} = {}", closure.rewrite(value)));
            } else if let Some(name) = closure.pending_types.pop_front() {
                let line = self.types.get(&name).or_fail(|| format!("type {name} is not defined"))?;
                types.push(closure.rewrite(line));
            } else {
                break;
            }
        }
        let mut attributes = Vec::new();
        for (number, canonical) in Self::by_canonical(&closure.attributes) {
            let group = self.attributes.get(&number).or_fail(|| format!("attribute group #{number} is not defined"))?;
            attributes.push(format!("attributes #{canonical} = {group}"));
        }
        let mut lines = entities;
        lines.extend(kernel_entry);
        lines.extend(named.into_iter().chain(nodes).chain(attributes).chain(types));
        lines.push(String::new());
        Ok(lines.join("\n"))
    }

    /// A line without its comment and its trailing spaces; a `;` inside a quoted string is kept.
    fn uncommented(line: &str) -> String {
        let mut quoted = false;
        for (index, character) in line.char_indices() {
            match character {
                '"' => quoted = !quoted,
                ';' if !quoted => return line[..index].trim_end().to_owned(),
                _ => {}
            }
        }
        line.trim_end().to_owned()
    }

    /// The name a `define` or `declare` line gives its function.
    fn function_name(line: &str) -> Result<String, CheckError> {
        let at = line.find('@').or_fail(|| format!("a function line without a name: `{line}`"))?;
        Self::name_at(&line[at + 1..]).or_fail(|| format!("a function line without a name: `{line}`"))
    }

    /// The identifier at the start of `text` (after its sigil): quoted, or a run of name characters.
    fn name_at(text: &str) -> Option<String> {
        if let Some(quoted) = text.strip_prefix('"') {
            return quoted.find('"').map(|end| format!("\"{}\"", &quoted[..end]));
        }
        let end = text.find(|c: char| !(c.is_ascii_alphanumeric() || "$._-".contains(c))).unwrap_or(text.len());
        (end > 0).then(|| text[..end].to_owned())
    }

    /// Each kernel of `!air.kernel`, with its node: the node's first global is the kernel.
    fn kernel_nodes(&self) -> Result<BTreeMap<String, u32>, CheckError> {
        let mut kernels = BTreeMap::new();
        let Some((_, list)) = self.named.iter().find(|(name, _)| name == "air.kernel") else {
            return Ok(kernels);
        };
        for item in list.trim_start_matches("!{").trim_end_matches('}').split(", ") {
            let number: u32 = item.trim_start_matches('!').parse().or_fail(|| format!("unreadable !air.kernel item `{item}`"))?;
            let node = self.metadata.get(&number).or_fail(|| format!("metadata !{number} is not defined"))?;
            let at = node.find('@').or_fail(|| format!("!{number} names no kernel"))?;
            kernels.insert(Self::name_at(&node[at + 1..]).or_fail(|| format!("!{number} names no kernel"))?, number);
        }
        Ok(kernels)
    }

    /// The text of a function or global, by name.
    fn entity(&self, name: &str) -> Result<&str, CheckError> {
        let found = self.definitions.get(name).or_else(|| self.globals.get(name)).or_else(|| self.declarations.get(name));
        found.map(String::as_str).or_fail(|| format!("@{name} is not defined"))
    }

    fn by_canonical(map: &BTreeMap<u32, usize>) -> Vec<(u32, usize)> {
        let mut pairs: Vec<(u32, usize)> = map.iter().map(|(&number, &canonical)| (number, canonical)).collect();
        pairs.sort_by_key(|&(_, canonical)| canonical);
        pairs
    }
}

impl<'a> Closure<'a> {
    fn new(module: &'a IrModule, kernel: &'a str) -> Self {
        Self {
            module,
            kernel,
            globals: BTreeMap::new(),
            metadata: BTreeMap::new(),
            attributes: BTreeMap::new(),
            types: BTreeMap::new(),
            entities: VecDeque::new(),
            nodes: VecDeque::new(),
            pending_types: VecDeque::new(),
        }
    }

    /// The text with every global, metadata node and attribute group renamed to its canonical name, and each newly
    /// reached entity queued. Debug locations are dropped.
    fn rewrite(&mut self, text: &str) -> String {
        let text = Self::without_debug_locations(text);
        let mut out = String::with_capacity(text.len());
        let mut rest = text.as_str();
        while let Some(index) = rest.find(['"', '@', '!', '#', '%']) {
            out.push_str(&rest[..index]);
            let (sigil, after) = rest[index..].split_at(1);
            if sigil == "\"" {
                let end = after.find('"').map_or(after.len(), |end| end + 1);
                out.push('"');
                out.push_str(&after[..end]);
                rest = &after[end..];
                continue;
            }
            let (reference, length) = Self::reference(sigil, after);
            match reference {
                Some(Reference::Global(name)) => {
                    out.push('@');
                    out.push_str(&self.global(name));
                }
                Some(Reference::Metadata(number)) => {
                    out.push('!');
                    out.push_str(&self.node(number).to_string());
                }
                Some(Reference::Attribute(number)) => {
                    out.push('#');
                    out.push_str(&self.attribute(number).to_string());
                }
                None => {
                    if sigil == "%"
                        && let Some(name) = IrModule::name_at(after)
                        && self.module.types.contains_key(&format!("%{name}"))
                    {
                        out.push('%');
                        out.push_str(&self.named_type(format!("%{name}")));
                        rest = &after[name.len()..];
                        continue;
                    }
                    out.push_str(sigil);
                }
            }
            rest = &after[length..];
        }
        out.push_str(rest);
        out
    }

    /// The reference after a sigil, and the bytes it spans after the sigil.
    fn reference(sigil: &str, after: &str) -> (Option<Reference>, usize) {
        let digits = after.find(|c: char| !c.is_ascii_digit()).unwrap_or(after.len());
        match sigil {
            "@" => IrModule::name_at(after).map_or((None, 0), |name| {
                let length = name.len();
                (Some(Reference::Global(name)), length)
            }),
            "!" if digits > 0 => (after[..digits].parse().ok().map(Reference::Metadata), digits),
            "#" if digits > 0 => (after[..digits].parse().ok().map(Reference::Attribute), digits),
            _ => (None, 0),
        }
    }

    fn without_debug_locations(text: &str) -> String {
        let mut out = String::with_capacity(text.len());
        let mut rest = text;
        while let Some(index) = rest.find(", !dbg !") {
            out.push_str(&rest[..index]);
            let after = &rest[index + ", !dbg !".len()..];
            rest = &after[after.find(|c: char| !c.is_ascii_digit()).unwrap_or(after.len())..];
        }
        out.push_str(rest);
        out
    }

    fn global(&mut self, name: String) -> String {
        if name == self.kernel || IrModule::INTRINSICS.iter().any(|prefix| name.starts_with(prefix)) {
            if !self.globals.contains_key(&name) && name != self.kernel {
                self.globals.insert(name.clone(), name.clone());
                self.entities.push_back(name.clone());
            }
            return name;
        }
        if let Some(canonical) = self.globals.get(&name) {
            return canonical.clone();
        }
        let canonical = format!("g{}", self.globals.len());
        self.globals.insert(name.clone(), canonical.clone());
        self.entities.push_back(name);
        canonical
    }

    fn node(&mut self, number: u32) -> usize {
        let next = self.metadata.len();
        *self.metadata.entry(number).or_insert_with(|| {
            self.nodes.push_back(number);
            next
        })
    }

    /// A named type's canonical name: `t` and its rank. Numbered copies of a template's struct (`%struct.Dot.2`) depend on
    /// the other kernels of the file; the type's definition is compared instead.
    fn named_type(&mut self, name: String) -> String {
        if let Some(canonical) = self.types.get(&name) {
            return canonical.clone();
        }
        let canonical = format!("t{}", self.types.len());
        self.types.insert(name.clone(), canonical.clone());
        self.pending_types.push_back(name);
        canonical
    }

    fn attribute(&mut self, number: u32) -> usize {
        let next = self.attributes.len();
        *self.attributes.entry(number).or_insert(next)
    }
}
