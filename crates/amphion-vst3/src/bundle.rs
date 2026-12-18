use std::fs;
use std::path::{Path, PathBuf};

/// Platform used to select the official VST3 bundle directory layout.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BundlePlatform {
    /// Linux ELF module bundle.
    LinuxX86_64,
    /// macOS universal or architecture-specific module bundle.
    MacOS,
    /// Windows x64 module bundle.
    WindowsX86_64,
}

/// Copies a compiled module into a standard Steinberg VST3 bundle.
///
/// The source library must already exist. This function creates the platform
/// directory layout and writes the macOS bundle metadata where applicable.
pub fn package_bundle(
    library: impl AsRef<Path>,
    destination: impl AsRef<Path>,
    platform: BundlePlatform,
) -> std::io::Result<PathBuf> {
    let bundle = destination.as_ref().join("Amphion.vst3");
    let (relative, filename) = match platform {
        BundlePlatform::LinuxX86_64 => ("Contents/x86_64-linux", "Amphion.so"),
        BundlePlatform::MacOS => ("Contents/MacOS", "Amphion"),
        BundlePlatform::WindowsX86_64 => ("Contents/x86_64-win", "Amphion.vst3"),
    };
    let module = bundle.join(relative).join(filename);
    fs::create_dir_all(module.parent().expect("module has a parent"))?;
    fs::copy(library, &module)?;
    if platform == BundlePlatform::MacOS {
        let contents = bundle.join("Contents");
        fs::write(contents.join("PkgInfo"), b"BNDL????")?;
        fs::write(
            contents.join("Info.plist"),
            "<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n<plist version=\"1.0\"><dict><key>CFBundleExecutable</key><string>Amphion</string><key>CFBundleIdentifier</key><string>org.amphion.vst3</string><key>CFBundleName</key><string>Amphion</string><key>CFBundlePackageType</key><string>BNDL</string></dict></plist>\n",
        )?;
    }
    Ok(bundle)
}
