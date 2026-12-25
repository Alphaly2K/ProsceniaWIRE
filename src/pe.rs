//! Shared PE header data structures used by the PE32+ loader.

#[derive(Debug, Clone)]
pub struct Section {
    pub name: String,
    pub virtual_size: u32,
    pub virtual_address: u32,
    pub raw_size: u32,
    pub raw_ptr: u32,
    pub characteristics: u32,
}

impl Section {
    pub fn is_executable(&self) -> bool {
        self.characteristics & 0x2000_0000 != 0
    }
    pub fn is_writable(&self) -> bool {
        self.characteristics & 0x8000_0000 != 0
    }
    pub fn contains_rva(&self, rva: u32) -> bool {
        let span = self.virtual_size.max(self.raw_size);
        rva >= self.virtual_address && rva < self.virtual_address + span
    }
}

#[derive(Debug, Clone, Copy, Default)]
pub struct DataDir {
    pub rva: u32,
    pub size: u32,
}

#[derive(Debug)]
pub struct ImportFunc {
    pub iat_rva: u32,
    pub name: Option<String>,
    pub ordinal: Option<u16>,
}

#[derive(Debug)]
pub struct ImportDll {
    pub dll: String,
    pub functions: Vec<ImportFunc>,
}
