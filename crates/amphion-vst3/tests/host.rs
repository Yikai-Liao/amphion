use amphion_vst3::{
    BundlePlatform, COMPONENT_CLASS_ID, CONTROLLER_CLASS_ID, format_parameter, package_bundle,
    parse_parameter,
};
use std::fs;
use std::path::PathBuf;
use vst3::ComRef;
use vst3::Steinberg::Vst::*;
use vst3::Steinberg::*;

#[test]
fn exported_factory_creates_processor_and_controller_interfaces() {
    unsafe {
        let factory_pointer = amphion_vst3::GetPluginFactory();
        let factory = ComRef::from_raw(factory_pointer).expect("factory pointer");
        assert_eq!(factory.countClasses(), 2);

        let mut component_pointer = std::ptr::null_mut();
        assert_eq!(
            factory.createInstance(
                COMPONENT_CLASS_ID.as_ptr().cast(),
                IComponent_iid.as_ptr().cast(),
                &mut component_pointer,
            ),
            kResultOk
        );
        let component =
            ComRef::from_raw(component_pointer.cast::<IComponent>()).expect("component interface");
        assert_eq!(component.initialize(std::ptr::null_mut()), kResultOk);
        assert_eq!(component.setActive(1), kResultOk);

        let mut processor_pointer = std::ptr::null_mut();
        assert_eq!(
            factory.createInstance(
                COMPONENT_CLASS_ID.as_ptr().cast(),
                IAudioProcessor_iid.as_ptr().cast(),
                &mut processor_pointer,
            ),
            kResultOk
        );
        let processor = ComRef::from_raw(processor_pointer.cast::<IAudioProcessor>())
            .expect("processor interface");
        for rate in [48_000.0, 47_952.0] {
            let mut setup = ProcessSetup {
                processMode: 0,
                symbolicSampleSize: SymbolicSampleSizes_::kSample32 as i32,
                maxSamplesPerBlock: 128,
                sampleRate: rate,
            };
            assert_eq!(processor.setupProcessing(&mut setup), kResultOk);
        }

        let mut controller_pointer = std::ptr::null_mut();
        assert_eq!(
            factory.createInstance(
                CONTROLLER_CLASS_ID.as_ptr().cast(),
                IEditController_iid.as_ptr().cast(),
                &mut controller_pointer,
            ),
            kResultOk
        );
        let controller = ComRef::from_raw(controller_pointer.cast::<IEditController>())
            .expect("controller interface");
        assert_eq!(controller.getParameterCount(), 13);
        let mut unit_pointer = std::ptr::null_mut();
        assert_eq!(
            factory.createInstance(
                CONTROLLER_CLASS_ID.as_ptr().cast(),
                IUnitInfo_iid.as_ptr().cast(),
                &mut unit_pointer,
            ),
            kResultOk
        );
        let units =
            ComRef::from_raw(unit_pointer.cast::<IUnitInfo>()).expect("unit info interface");
        assert_eq!(units.getUnitCount(), 5);
        let mut unit = std::mem::MaybeUninit::<UnitInfo>::zeroed();
        assert_eq!(units.getUnitInfo(1, unit.as_mut_ptr()), kResultOk);
        assert_eq!(unit.assume_init().id, 1);
        let mut info = std::mem::MaybeUninit::<ParameterInfo>::zeroed();
        assert_eq!(controller.getParameterInfo(0, info.as_mut_ptr()), kResultOk);
        let info = info.assume_init();
        assert_eq!(info.id, amphion_core::param_id("exciter.hardness"));
        let text = format_parameter(info.id, 0.5).unwrap();
        assert_eq!(parse_parameter(info.id, &text), Some(0.5));
    }
}

#[test]
fn bundle_packager_writes_linux_and_macos_layouts() {
    let root = std::env::var_os("TMPDIR")
        .map(PathBuf::from)
        .expect("task TMPDIR is configured")
        .join(format!("amphion-host-test-{}", std::process::id()));
    fs::create_dir_all(&root).unwrap();
    let library = root.join("Amphion.so");
    fs::write(&library, b"module bytes").unwrap();

    let linux = package_bundle(&library, root.join("linux"), BundlePlatform::LinuxX86_64).unwrap();
    assert_eq!(
        fs::read(linux.join("Contents/x86_64-linux/Amphion.so")).unwrap(),
        b"module bytes"
    );
    let windows = package_bundle(
        &library,
        root.join("windows"),
        BundlePlatform::WindowsX86_64,
    )
    .unwrap();
    assert_eq!(
        fs::read(windows.join("Contents/x86_64-win/Amphion.vst3")).unwrap(),
        b"module bytes"
    );
    let mac = package_bundle(&library, root.join("mac"), BundlePlatform::MacOS).unwrap();
    assert!(mac.join("Contents/MacOS/Amphion").is_file());
    assert_eq!(fs::read(mac.join("Contents/PkgInfo")).unwrap(), b"BNDL????");
    let plist = fs::read_to_string(mac.join("Contents/Info.plist")).unwrap();
    assert!(plist.contains("<string>BNDL</string>"));
    let _ = fs::remove_dir_all(root);
}
