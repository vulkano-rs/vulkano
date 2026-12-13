//! Interface fingerprint of a SPIR-V module, computed by reflection over
//! the parsed module (`vulkano::shader::spirv::Spirv`, the same parser
//! the `vulkano_shaders::shader!` generator uses) rather than by walking
//! raw words.
//!
//! The fingerprint is FNV-1a over a structural rendering of the module's
//! interface: capabilities, extensions, memory model, entry points (with
//! their interface variables), names, decorations, and type declarations.
//! Id references are replaced by *structural tokens* — memoized hashes of
//! the referenced definition (recursively tokenizing its own id operands,
//! with a cycle marker for recursive types) — so the result is invariant
//! under id renumbering caused by unrelated body edits (e.g. naga
//! deduplicating a float literal), while any change to the interface
//! graph (struct members, types, decorations, entry points, array
//! lengths, names) changes the hash. Array-length constants contribute
//! their value words (mirroring the generator's `TypeArray` handling), so
//! length changes are caught without their ids mattering. Body-only
//! instructions (function bodies, non-length constants, dead globals)
//! are never visited unless referenced from the interface.
//!
//! Intended use: a build script writes this hash to `<name>.iface` in its
//! output directory with write-if-changed semantics, and the consuming
//! `vulkano_shaders::shader!` invocation tracks that file via an
//! `include_bytes!` const, so dependent crates recompile exactly when a
//! reflected shader interface changes.
//!
//! # Panics
//!
//! Panics if `words` is not a valid SPIR-V module. Defining instructions
//! outside the handled set (rare body instructions reachable from the
//! interface, e.g. a global `AccessChain` initializer) fall back to
//! hashing their full rendering — renumber-sensitive, but only ever a
//! spurious "changed".

use std::collections::{HashMap, HashSet};
use vulkano::shader::spirv::{Decoration, ExecutionMode, Id, Instruction, Instruction::*, Spirv};

const INIT: u64 = 0xcbf2_9ce4_8422_2325;
/// Token returned when structural hashing revisits an id already on the
/// recursion stack (recursive type through a pointer).
const CYCLE_TAG: u64 = 0xc7c1_e000_0000_0001;

struct Fp<'a> {
    spirv: &'a Spirv,
    memo: HashMap<Id, u64>,
    in_progress: HashSet<Id>,
    hash: u64,
}

impl Fp<'_> {
    fn mix(&mut self, w: u64) {
        self.hash ^= w;
        self.hash = self.hash.wrapping_mul(0x0000_0100_0000_01b3);
    }

    fn tag(&mut self, tag: &str) {
        self.mix_str(tag);
    }

    fn mix_str(&mut self, s: &str) {
        self.mix(s.len() as u64);
        for b in s.bytes() {
            self.mix(b as u64);
        }
    }

    fn mix_debug(&mut self, value: &dyn std::fmt::Debug) {
        self.mix_str(&format!("{value:?}"));
    }

    fn mix_u32(&mut self, v: u32) {
        self.mix(v as u64);
    }

    fn mix_token(&mut self, id: Id) {
        let t = self.token(id);
        self.mix(t);
    }

    fn mix_tokens(&mut self, ids: &[Id]) {
        self.mix(ids.len() as u64);
        for &id in ids {
            self.mix_token(id);
        }
    }

    /// Structural token for a definition: hash of its defining
    /// instruction with id operands recursively tokenized (memoized;
    /// cycles contribute `CYCLE_TAG`).
    fn token(&mut self, id: Id) -> u64 {
        if let Some(&t) = self.memo.get(&id) {
            return t;
        }
        if !self.in_progress.insert(id) {
            return CYCLE_TAG;
        }
        let saved = self.hash;
        self.hash = INIT;
        self.hash_instruction(self.spirv.id(id).instruction());
        let t = self.hash;
        self.hash = saved;
        self.in_progress.remove(&id);
        self.memo.insert(id, t);
        t
    }

    fn mix_decoration(&mut self, decoration: &Decoration) {
        match decoration {
            Decoration::UniformId { execution } => {
                self.tag("UniformId");
                self.mix_token(*execution);
            }
            Decoration::AlignmentId { alignment } => {
                self.tag("AlignmentId");
                self.mix_token(*alignment);
            }
            Decoration::MaxByteOffsetId { max_byte_offset } => {
                self.tag("MaxByteOffsetId");
                self.mix_token(*max_byte_offset);
            }
            other => self.mix_debug(other),
        }
    }

    fn mix_execution_mode(&mut self, mode: &ExecutionMode) {
        match mode {
            ExecutionMode::SubgroupsPerWorkgroupId {
                subgroups_per_workgroup,
            } => {
                self.tag("SubgroupsPerWorkgroupId");
                self.mix_token(*subgroups_per_workgroup);
            }
            ExecutionMode::LocalSizeId {
                x_size,
                y_size,
                z_size,
            } => {
                self.tag("LocalSizeId");
                self.mix_token(*x_size);
                self.mix_token(*y_size);
                self.mix_token(*z_size);
            }
            ExecutionMode::LocalSizeHintId {
                x_size_hint,
                y_size_hint,
                z_size_hint,
            } => {
                self.tag("LocalSizeHintId");
                self.mix_token(*x_size_hint);
                self.mix_token(*y_size_hint);
                self.mix_token(*z_size_hint);
            }
            ExecutionMode::MaxNodeRecursionAMDX {
                number_of_recursions,
            } => {
                self.tag("MaxNodeRecursionAMDX");
                self.mix_token(*number_of_recursions);
            }
            ExecutionMode::StaticNumWorkgroupsAMDX {
                x_size,
                y_size,
                z_size,
            } => {
                self.tag("StaticNumWorkgroupsAMDX");
                self.mix_token(*x_size);
                self.mix_token(*y_size);
                self.mix_token(*z_size);
            }
            other => self.mix_debug(other),
        }
    }

    /// Structural hash of a defining instruction (type, constant,
    /// variable, function header, ...). Result ids themselves are
    /// ignored (identity is meaningless); referenced ids enter via
    /// `token`, literals/enums/strings raw.
    fn hash_instruction(&mut self, instr: &Instruction) {
        match instr {
            TypeVoid { .. } => self.tag("TypeVoid"),
            TypeBool { .. } => self.tag("TypeBool"),
            TypeInt {
                width, signedness, ..
            } => {
                self.tag("TypeInt");
                self.mix_u32(*width);
                self.mix_u32(*signedness);
            }
            TypeFloat { width, .. } => {
                self.tag("TypeFloat");
                self.mix_u32(*width);
            }
            TypeVector {
                component_type,
                component_count,
                ..
            } => {
                self.tag("TypeVector");
                self.mix_token(*component_type);
                self.mix_u32(*component_count);
            }
            TypeMatrix {
                column_type,
                column_count,
                ..
            } => {
                self.tag("TypeMatrix");
                self.mix_token(*column_type);
                self.mix_u32(*column_count);
            }
            TypeImage {
                sampled_type,
                dim,
                depth,
                arrayed,
                ms,
                sampled,
                image_format,
                access_qualifier,
                ..
            } => {
                self.tag("TypeImage");
                self.mix_token(*sampled_type);
                self.mix_debug(dim);
                self.mix_u32(*depth);
                self.mix_u32(*arrayed);
                self.mix_u32(*ms);
                self.mix_u32(*sampled);
                self.mix_debug(image_format);
                self.mix_debug(access_qualifier);
            }
            TypeSampler { .. } => self.tag("TypeSampler"),
            TypeSampledImage { image_type, .. } => {
                self.tag("TypeSampledImage");
                self.mix_token(*image_type);
            }
            TypeArray {
                element_type,
                length,
                ..
            } => {
                self.tag("TypeArray");
                self.mix_token(*element_type);
                self.tag("length");
                match self.spirv.id(*length).instruction() {
                    Constant { value, .. } | SpecConstant { value, .. } => {
                        for &v in value {
                            self.mix_u32(v);
                        }
                    }
                    _ => self.mix_token(*length),
                }
            }
            TypeRuntimeArray { element_type, .. } => {
                self.tag("TypeRuntimeArray");
                self.mix_token(*element_type);
            }
            TypeStruct { member_types, .. } => {
                self.tag("TypeStruct");
                self.mix_tokens(member_types);
            }
            TypeOpaque { name, .. } => {
                self.tag("TypeOpaque");
                self.mix_str(name);
            }
            TypePointer {
                storage_class, ty, ..
            } => {
                self.tag("TypePointer");
                self.mix_debug(storage_class);
                self.mix_token(*ty);
            }
            TypeFunction {
                return_type,
                parameter_types,
                ..
            } => {
                self.tag("TypeFunction");
                self.mix_token(*return_type);
                self.mix_tokens(parameter_types);
            }
            TypeEvent { .. } => self.tag("TypeEvent"),
            TypeDeviceEvent { .. } => self.tag("TypeDeviceEvent"),
            TypeReserveId { .. } => self.tag("TypeReserveId"),
            TypeQueue { .. } => self.tag("TypeQueue"),
            TypePipe { qualifier, .. } => {
                self.tag("TypePipe");
                self.mix_debug(qualifier);
            }
            TypeForwardPointer {
                pointer_type,
                storage_class,
            } => {
                self.tag("TypeForwardPointer");
                self.mix_token(*pointer_type);
                self.mix_debug(storage_class);
            }
            TypePipeStorage { .. } => self.tag("TypePipeStorage"),
            TypeNamedBarrier { .. } => self.tag("TypeNamedBarrier"),
            TypeAccelerationStructureKHR { .. } => self.tag("TypeAccelerationStructureKHR"),
            TypeCooperativeMatrixNV {
                component_type,
                execution,
                rows,
                columns,
                ..
            } => {
                self.tag("TypeCooperativeMatrixNV");
                self.mix_token(*component_type);
                self.mix_token(*execution);
                self.mix_token(*rows);
                self.mix_token(*columns);
            }
            Constant {
                result_type_id,
                value,
                ..
            } => {
                self.tag("Constant");
                self.mix_token(*result_type_id);
                self.mix(value.len() as u64);
                for &v in value {
                    self.mix_u32(v);
                }
            }
            SpecConstant {
                result_type_id,
                value,
                ..
            } => {
                self.tag("SpecConstant");
                self.mix_token(*result_type_id);
                self.mix(value.len() as u64);
                for &v in value {
                    self.mix_u32(v);
                }
            }
            ConstantTrue { result_type_id, .. } => {
                self.tag("ConstantTrue");
                self.mix_token(*result_type_id);
            }
            ConstantFalse { result_type_id, .. } => {
                self.tag("ConstantFalse");
                self.mix_token(*result_type_id);
            }
            ConstantNull { result_type_id, .. } => {
                self.tag("ConstantNull");
                self.mix_token(*result_type_id);
            }
            SpecConstantTrue { result_type_id, .. } => {
                self.tag("SpecConstantTrue");
                self.mix_token(*result_type_id);
            }
            SpecConstantFalse { result_type_id, .. } => {
                self.tag("SpecConstantFalse");
                self.mix_token(*result_type_id);
            }
            ConstantComposite {
                result_type_id,
                constituents,
                ..
            } => {
                self.tag("ConstantComposite");
                self.mix_token(*result_type_id);
                self.mix_tokens(constituents);
            }
            SpecConstantComposite {
                result_type_id,
                constituents,
                ..
            } => {
                self.tag("SpecConstantComposite");
                self.mix_token(*result_type_id);
                self.mix_tokens(constituents);
            }
            ConstantSampler {
                result_type_id,
                sampler_addressing_mode,
                param,
                sampler_filter_mode,
                ..
            } => {
                self.tag("ConstantSampler");
                self.mix_token(*result_type_id);
                self.mix_debug(sampler_addressing_mode);
                self.mix_u32(*param);
                self.mix_debug(sampler_filter_mode);
            }
            SpecConstantOp {
                result_type_id,
                opcode,
                ..
            } => {
                self.tag("SpecConstantOp");
                self.mix_token(*result_type_id);
                self.mix_debug(opcode);
            }
            Undef { result_type_id, .. } => {
                self.tag("Undef");
                self.mix_token(*result_type_id);
            }
            Variable {
                result_type_id,
                storage_class,
                initializer,
                ..
            } => {
                self.tag("Variable");
                self.mix_token(*result_type_id);
                self.mix_debug(storage_class);
                match initializer {
                    Some(init) => self.mix_token(*init),
                    None => self.mix(0),
                }
            }
            Function {
                result_type_id,
                function_control,
                function_type,
                ..
            } => {
                self.tag("Function");
                self.mix_token(*result_type_id);
                self.mix_debug(function_control);
                self.mix_token(*function_type);
            }
            ExtInstImport { name, .. } => {
                self.tag("ExtInstImport");
                self.mix_str(name);
            }
            String { string, .. } => {
                self.tag("String");
                self.mix_str(string);
            }
            DecorationGroup { .. } => self.tag("DecorationGroup"),
            VariableLengthArrayINTEL {
                result_type_id,
                lenght,
                ..
            } => {
                self.tag("VariableLengthArrayINTEL");
                self.mix_token(*result_type_id);
                self.mix_token(*lenght);
            }
            // Body instructions occasionally reachable from the interface
            // (e.g. a global AccessChain initializer): hash their full
            // rendering. Renumber-sensitive, but only ever a spurious
            // "changed" — structural changes still register.
            other => {
                self.tag("Unhandled");
                self.mix_debug(other);
            }
        }
    }
}

pub fn iface_fingerprint(words: &[u32]) -> u64 {
    let spirv = Spirv::new(words).expect("iface_fingerprint: invalid SPIR-V module");
    let mut fp = Fp {
        spirv: &spirv,
        memo: HashMap::new(),
        in_progress: HashSet::new(),
        hash: INIT,
    };

    for instr in spirv.capabilities() {
        match instr {
            Capability { capability } => {
                fp.tag("Capability");
                fp.mix_debug(capability);
            }
            other => panic!("iface_fingerprint: unexpected capabilities instruction {other:?}"),
        }
    }
    for instr in spirv.extensions() {
        match instr {
            Extension { name } => {
                fp.tag("Extension");
                fp.mix_str(name);
            }
            other => panic!("iface_fingerprint: unexpected extensions instruction {other:?}"),
        }
    }
    for instr in spirv.ext_inst_imports() {
        match instr {
            ExtInstImport { name, .. } => {
                fp.tag("ExtInstImport");
                fp.mix_str(name);
            }
            other => panic!("iface_fingerprint: unexpected ext-inst-import instruction {other:?}"),
        }
    }
    match spirv.memory_model() {
        MemoryModel {
            addressing_model,
            memory_model,
        } => {
            fp.tag("MemoryModel");
            fp.mix_debug(addressing_model);
            fp.mix_debug(memory_model);
        }
        other => panic!("iface_fingerprint: unexpected memory-model instruction {other:?}"),
    }
    for instr in spirv.entry_points() {
        match instr {
            EntryPoint {
                execution_model,
                entry_point,
                name,
                interface,
            } => {
                fp.tag("EntryPoint");
                fp.mix_debug(execution_model);
                fp.mix_token(*entry_point);
                fp.mix_str(name);
                fp.mix_tokens(interface);
            }
            other => panic!("iface_fingerprint: unexpected entry-point instruction {other:?}"),
        }
    }
    for instr in spirv.execution_modes() {
        match instr {
            Instruction::ExecutionMode { entry_point, mode }
            | ExecutionModeId { entry_point, mode } => {
                fp.tag("ExecutionMode");
                fp.mix_token(*entry_point);
                fp.mix_execution_mode(mode);
            }
            other => panic!("iface_fingerprint: unexpected execution-mode instruction {other:?}"),
        }
    }
    for instr in spirv.names() {
        match instr {
            Name { target, name } => {
                fp.tag("Name");
                fp.mix_token(*target);
                fp.mix_str(name);
            }
            MemberName { ty, member, name } => {
                fp.tag("MemberName");
                fp.mix_token(*ty);
                fp.mix_u32(*member);
                fp.mix_str(name);
            }
            other => panic!("iface_fingerprint: unexpected name instruction {other:?}"),
        }
    }
    for instr in spirv.decorations() {
        match instr {
            Decorate { target, decoration }
            | DecorateId { target, decoration }
            | DecorateString { target, decoration } => {
                fp.tag("Decorate");
                fp.mix_token(*target);
                fp.mix_decoration(decoration);
            }
            MemberDecorate {
                structure_type,
                member,
                decoration,
            }
            | MemberDecorateString {
                struct_type: structure_type,
                member,
                decoration,
            } => {
                fp.tag("MemberDecorate");
                fp.mix_token(*structure_type);
                fp.mix_u32(*member);
                fp.mix_decoration(decoration);
            }
            DecorationGroup { .. } => fp.tag("DecorationGroup"),
            GroupDecorate {
                decoration_group,
                targets,
            } => {
                fp.tag("GroupDecorate");
                fp.mix_token(*decoration_group);
                fp.mix_tokens(targets);
            }
            GroupMemberDecorate {
                decoration_group,
                targets,
            } => {
                fp.tag("GroupMemberDecorate");
                fp.mix_token(*decoration_group);
                fp.mix(targets.len() as u64);
                for &(target, member) in targets {
                    fp.mix_token(target);
                    fp.mix_u32(member);
                }
            }
            other => panic!("iface_fingerprint: unexpected decoration instruction {other:?}"),
        }
    }
    for instr in spirv.types() {
        fp.hash_instruction(instr);
    }
    fp.hash
}

#[cfg(test)]
mod tests {
    use super::iface_fingerprint;

    fn module(instrs: &[(u16, &[u32])]) -> Vec<u32> {
        let mut w = vec![0x0723_0203, 0x0001_0600, 0, 0, 0];
        for &(op, ops) in instrs {
            w.push((((ops.len() + 1) as u32) << 16) | op as u32);
            w.extend_from_slice(ops);
        }
        w
    }

    /// Base module with ids offset by `id_start`; an unrelated body
    /// constant is inserted when `extra_const`.
    fn sample(id_start: u32, int_width: u32, array_len: u32, extra_const: bool) -> Vec<u32> {
        let s = id_start;
        let mut instrs: Vec<(u16, Vec<u32>)> = Vec::new();
        instrs.push((17, vec![1])); // OpCapability Matrix
        instrs.push((14, vec![0, 0])); // OpMemoryModel Logical/Simple
        if extra_const {
            instrs.push((43, vec![s + 2, s + 21, 0x3f80_0000])); // OpConstant float 1.0 (body;
                                                                 // type field unused by parser
                                                                 // indexing)
        }
        instrs.push((19, vec![s + 1])); // OpTypeVoid
        instrs.push((21, vec![s + 2, int_width, 0])); // OpTypeInt
        instrs.push((23, vec![s + 3, s + 2, 4])); // OpTypeVector vec4<int>
        instrs.push((43, vec![s + 2, s + 4, array_len])); // OpConstant length
        instrs.push((28, vec![s + 5, s + 3, s + 4])); // OpTypeArray
        instrs.push((30, vec![s + 6, s + 5, s + 1])); // OpTypeStruct
        instrs.push((32, vec![s + 7, 12, s + 6])); // OpTypePointer Uniform
        instrs.push((59, vec![s + 7, s + 8, 12])); // OpVariable
        instrs.push((54, vec![s + 1, s + 9, 0, s + 1])); // OpFunction
        instrs.push((15, vec![0, s + 9, 0x6e69_616d, 0, s + 8])); // OpEntryPoint "main" [var]
        instrs.push((5, vec![s + 8, 0x6d75_6e69, 0])); // OpName "uni\0"
        let refs: Vec<(u16, &[u32])> = instrs
            .iter()
            .map(|(op, ops)| (*op, ops.as_slice()))
            .collect();
        module(&refs)
    }

    #[test]
    fn stable_under_renumbering_and_body_const_insertion() {
        let a = sample(0, 32, 16, false);
        let b = sample(100, 32, 16, true);
        assert_eq!(iface_fingerprint(&a), iface_fingerprint(&b));
    }

    #[test]
    fn changes_on_type_edit() {
        let a = sample(0, 32, 16, false);
        let b = sample(0, 64, 16, false);
        assert_ne!(iface_fingerprint(&a), iface_fingerprint(&b));
    }

    #[test]
    fn changes_on_array_length_edit() {
        let a = sample(0, 32, 16, false);
        let b = sample(0, 32, 32, false);
        assert_ne!(iface_fingerprint(&a), iface_fingerprint(&b));
    }
}
