//! Plugin host: discovery, version selection, registration, runtime unload.

use std::path::{Path, PathBuf};
use std::sync::Arc;

use bae_gpu::{GpuContext, wgpu};
use bae_model::{EffectDef, PrimPath, Time};
use bae_plugin::declarative::create_image;
use bae_plugin::host::{EffectRegistries, LoadError, PluginDir, PluginHost, Scope};
use bae_plugin::{DeclarativeEffect, DirSource};
use bae_render::{EffectParams, GpuImage, IRect, RenderEffect, RenderError};

fn manifest(version: &str) -> String {
    format!(
        r#"schema_version = 1
[plugin]
id = "com.example.tint"
version = "{version}"
api = "0.1"
name = "Tint"
[[effect]]
id = "tint"
name = "Tint"
category = "Color Correction"
implementation = "wgsl"
shader = "tint.wgsl"
[[effect.param]]
id = 1
key = "amount"
type = "float"
name = "Amount"
default = 0.5
range = [0.0, 1.0]
"#
    )
}

const SHADER: &str =
    "fn tint(c: vec4<f32>, px: BaePixel) -> vec4<f32> { return c * (1.0 - params.amount); }\n";

fn write_package(root: &Path, version: &str) -> PathBuf {
    std::fs::create_dir_all(root).unwrap();
    std::fs::write(root.join("bae-plugin.toml"), manifest(version)).unwrap();
    std::fs::write(root.join("tint.wgsl"), SHADER).unwrap();
    root.to_owned()
}

#[test]
fn discovery_and_version_selection() {
    let tmp = tempfile::tempdir().unwrap();
    let user = tmp.path().join("user");
    let project = tmp.path().join("project");
    // Installed layout <id>/<version>/ and a flat development layout.
    write_package(&user.join("com.example.tint/1.0.0"), "1.0.0");
    write_package(&user.join("com.example.tint/1.2.0"), "1.2.0");
    write_package(&project.join("tint"), "1.2.0");
    std::fs::create_dir_all(user.join(".trash/x")).unwrap();
    std::fs::create_dir_all(user.join("broken")).unwrap();
    std::fs::write(user.join("broken/bae-plugin.toml"), "schema_version = 1\n").unwrap();

    assert_eq!(PluginHost::discover(&user).len(), 3);
    let dirs = [
        PluginDir::new(&user, Scope::User),
        PluginDir::new(&project, Scope::Project),
    ];
    let report = PluginHost::scan(&dirs);
    assert_eq!(report.candidates.len(), 3);
    assert_eq!(report.failed.len(), 1);
    assert!(
        report.failed[0].1[0].message.contains("plugin"),
        "{:?}",
        report.failed
    );
    let active = PluginHost::select(&report.candidates);
    assert_eq!(active.len(), 1);
    // Highest version; the tie between user 1.2.0 and project 1.2.0 goes to the project.
    assert_eq!(active[0].manifest.plugin.version.to_string(), "1.2.0");
    assert_eq!(active[0].scope, Scope::Project);

    let mut regs = EffectRegistries::default();
    let mut host = PluginHost::new();
    let (loaded, problems) = host.load_dirs(&dirs, &mut regs);
    assert_eq!(loaded, ["com.example.tint"]);
    assert_eq!(problems.len(), 1);
    assert_eq!(host.get("com.example.tint").unwrap().scope, Scope::Project);
}

#[test]
fn register_update_and_unload() {
    let tmp = tempfile::tempdir().unwrap();
    let mut regs = EffectRegistries::default();
    let mut host = PluginHost::new();
    let v1 = write_package(&tmp.path().join("v1"), "1.0.0");
    let v2 = write_package(&tmp.path().join("v2"), "2.0.0");

    let p = host
        .load_from(&DirSource::new(&v1), Scope::User, &mut regs)
        .unwrap();
    assert_eq!(p.effects.len(), 1);
    let def = regs.definitions.get("com.example.tint/tint").unwrap();
    assert_eq!(def.plugin.as_ref().unwrap().version, "1.0.0");
    assert_eq!(def.category, "Color Correction");
    assert!(regs.library.get("com.example.tint/tint").is_some());

    // Loading another version replaces the first (update without restart).
    host.load_from(&DirSource::new(&v2), Scope::User, &mut regs)
        .unwrap();
    assert_eq!(host.plugins().len(), 1);
    assert_eq!(
        regs.definitions
            .get("com.example.tint/tint")
            .unwrap()
            .plugin
            .as_ref()
            .unwrap()
            .version,
        "2.0.0"
    );
    assert_eq!(regs.library.len(), 1);

    // A render graph holding the effect keeps it alive across the unload.
    let held = regs.library.get("com.example.tint/tint").unwrap().clone();
    let report = host.unload("com.example.tint", &mut regs).unwrap();
    assert_eq!(report.definitions_removed, 1);
    assert_eq!(report.effects_removed, 1);
    assert_eq!(report.effects_in_use, 1);
    assert!(regs.definitions.get("com.example.tint/tint").is_none());
    assert!(regs.library.is_empty());
    assert_eq!(Arc::strong_count(&held), 1);
    drop(held);
    assert!(host.unload("com.example.tint", &mut regs).is_none());
}

#[test]
fn searching_again_loads_what_is_new_and_unloads_what_is_gone() {
    let tmp = tempfile::tempdir().unwrap();
    let (at, dirs) = (
        tmp.path().join("tint"),
        [PluginDir::new(tmp.path(), Scope::User)],
    );
    let mut regs = EffectRegistries::default();
    let mut host = PluginHost::new();
    let search = |host: &mut PluginHost, regs: &mut EffectRegistries| {
        let (found, gone, problems) = host.search_again(&dirs, regs);
        assert!(problems.is_empty(), "{problems:?}");
        (found, gone)
    };
    assert_eq!(search(&mut host, &mut regs), (0, 0));
    write_package(&at, "1.0.0");
    assert_eq!(search(&mut host, &mut regs), (1, 0));
    let before = regs.library.get("com.example.tint/tint").unwrap().clone();
    assert_eq!(search(&mut host, &mut regs), (0, 0));
    let after = regs.library.get("com.example.tint/tint").unwrap().clone();
    assert!(Arc::ptr_eq(&before, &after), "left as it is");
    write_package(&at, "1.1.0");
    assert_eq!(search(&mut host, &mut regs), (1, 1));
    std::fs::remove_dir_all(&at).unwrap();
    assert_eq!(search(&mut host, &mut regs), (0, 1));
    assert!(regs.library.is_empty());
}

#[test]
fn built_in_effects_win_conflicts() {
    let tmp = tempfile::tempdir().unwrap();
    let mut regs = EffectRegistries::default();
    regs.definitions.register(EffectDef {
        match_name: "com.example.tint/tint".into(),
        name: "Built-in".into(),
        category: String::new(),
        plugin: None,
        params: Vec::new(),
        thread_safe: true,
        gpu: true,
    });
    let pkg = write_package(&tmp.path().join("p"), "1.0.0");
    let err = PluginHost::new()
        .load_from(&DirSource::new(&pkg), Scope::User, &mut regs)
        .unwrap_err();
    assert!(matches!(err, LoadError::Conflict { .. }), "{err}");
    assert_eq!(
        regs.definitions.get("com.example.tint/tint").unwrap().name,
        "Built-in"
    );
}

#[test]
fn official_examples_load_through_the_host() {
    let examples = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../plugins/examples");
    let mut regs = EffectRegistries::default();
    let mut host = PluginHost::new();
    let (loaded, problems) = host.load_dirs(&[PluginDir::new(examples, Scope::Bundled)], &mut regs);
    // The native Rust example is a source checkout: its library is built by
    // `tests/native.rs`, not here, and an unbuilt native plugin fails to load.
    assert_eq!(problems.len(), 1, "{problems:#?}");
    assert!(problems[0].0.ends_with("duotone-rs"), "{problems:#?}");
    assert!(
        problems[0].1[0].message.contains("has not been built"),
        "{problems:#?}"
    );
    assert_eq!(
        loaded,
        [
            "com.example.align-to-grid",
            "com.example.box-blur",
            "com.example.composition-report",
            "com.example.fade-selected",
            "com.example.posterize",
            "com.example.vignette"
        ]
    );
    assert_eq!(regs.library.len(), 3);
    assert!(
        regs.definitions
            .get("com.example.vignette/vignette")
            .is_some()
    );
    assert!(
        host.commands()
            .get("plugin.com.example.align-to-grid.align-to-grid")
            .is_some()
    );
}

fn context() -> Option<Arc<GpuContext>> {
    bae_gpu::testing::shared_context()
}

/// Live wgpu objects the application holds (pipelines, layouts, shaders,
/// buffers, textures, views, bind groups).
fn live_objects(gpu: &GpuContext) -> Option<[usize; 8]> {
    let report = gpu.instance().generate_report()?;
    let h = &report.hub;
    Some([
        h.compute_pipelines.num_kept_from_user,
        h.pipeline_layouts.num_kept_from_user,
        h.bind_group_layouts.num_kept_from_user,
        h.shader_modules.num_kept_from_user,
        h.buffers.num_kept_from_user,
        h.textures.num_kept_from_user,
        h.texture_views.num_kept_from_user,
        h.bind_groups.num_kept_from_user,
    ])
}

/// Spec §22.3 acceptance 3: load → render → unload, 100 times, no GPU leak.
#[test]
fn runtime_load_unload_does_not_leak_gpu_resources() {
    let Some(gpu) = context() else { return };
    let tmp = tempfile::tempdir().unwrap();
    let pkg = write_package(&tmp.path().join("p"), "1.0.0");
    let mut regs = EffectRegistries::default();
    let mut host = PluginHost::new();
    let input = create_image(
        &gpu,
        IRect::from_size(32, 32),
        1.0,
        wgpu::TextureFormat::Rgba16Float,
    )
    .unwrap();
    let inst = RenderEffect {
        path: PrimPath::new("/comps/main/layers/a/effects/fx").unwrap(),
        effect: "com.example.tint/tint".into(),
        enabled: true,
        params: Vec::new(),
    };

    let mut cycle = |regs: &mut EffectRegistries| {
        host.load_from(&DirSource::new(&pkg), Scope::User, regs)
            .unwrap();
        let effect = host.get("com.example.tint").unwrap().effects[0].clone();
        let params = EffectParams {
            time: Time::ZERO,
            scale: 1.0,
            ..EffectParams::new(&inst)
        };
        let mut encoder = gpu
            .device()
            .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
        let mut alloc =
            |r: IRect, s: f64, f: wgpu::TextureFormat, _| -> Result<GpuImage, RenderError> {
                create_image(&gpu, r, s, f)
            };
        let out = DeclarativeEffect::render_with(
            &effect,
            &gpu,
            &mut encoder,
            wgpu::TextureFormat::Rgba16Float,
            &mut alloc,
            &params,
            &input,
            input.rect,
        )
        .unwrap();
        gpu.flush_writes();
        gpu.queue().submit([encoder.finish()]);
        drop(out);
        drop(effect);
        let report = host.unload("com.example.tint", regs).unwrap();
        assert_eq!(report.effects_in_use, 0);
        gpu.wait_idle().unwrap();
    };

    // Warm up once (lazily created device-level objects), then measure.
    cycle(&mut regs);
    let Some(baseline) = live_objects(&gpu) else {
        eprintln!("wgpu resource report unavailable; skipping the leak check");
        return;
    };
    for _ in 0..100 {
        cycle(&mut regs);
    }
    assert_eq!(live_objects(&gpu).unwrap(), baseline);
    assert!(regs.definitions.iter().next().is_none() && regs.library.is_empty());
}

/// All 19 official plugins packaged in `market/packages/*.baeplugin` (10 effects, 3 preset packs /
/// 34 presets, 5 scripts with `project = "write"` / 12 commands, 1 project template) load cleanly
/// from both macOS (`Contents/Resources/market/built-in`) and Windows (`market/built-in`) personal
/// staging layouts when `images/cover.jpg` is stripped without `bae-market`.
///
/// The same cover-less package is still strictly rejected by `Package::load` (`bae plugin check`)
/// and by `Scope::User` loading, and a missing `plugin.icon` that happens to share the `cover`
/// path is never masked by the built-in market-media exemption.
#[test]
fn builtin_scope_loads_all_19_official_plugins_without_cover() {
    use std::collections::{BTreeMap, BTreeSet};
    use std::io::Read as _;
    use std::sync::Mutex;

    use bae_app::AppBuilder;
    use bae_model::DynCommand;
    use bae_plugin::scripts::{ScriptBindings, ScriptEntry, TemplateEntry};
    use bae_plugin::{MemorySource, Package, PluginModule, PluginRuntime};

    #[derive(Debug, Default)]
    struct RecordedBindings {
        scripts: Mutex<BTreeMap<String, Vec<ScriptEntry>>>,
        templates: Mutex<BTreeMap<String, Vec<TemplateEntry>>>,
    }
    impl ScriptBindings for RecordedBindings {
        fn update(&self, id: &str, entries: &[ScriptEntry], templates: &[TemplateEntry]) {
            self.scripts
                .lock()
                .unwrap()
                .insert(id.to_owned(), entries.to_vec());
            self.templates
                .lock()
                .unwrap()
                .insert(id.to_owned(), templates.to_vec());
        }
    }

    fn stage_official_packages_without_cover(packages_dir: &Path, built_in: &Path) -> usize {
        std::fs::create_dir_all(built_in).unwrap();
        let mut unpacked = 0usize;
        for entry in std::fs::read_dir(packages_dir).unwrap() {
            let path = entry.unwrap().path();
            if path.extension().and_then(|s| s.to_str()) != Some("baeplugin") {
                continue;
            }
            let stem = path.file_stem().unwrap().to_str().unwrap();
            let id = stem
                .rsplit_once('-')
                .map(|(id, _)| id)
                .expect("package filename <id>-<version>.baeplugin");
            let dest_root = built_in.join(id);
            let file = std::fs::File::open(&path).unwrap();
            let mut archive = zip::ZipArchive::new(file).unwrap();
            for i in 0..archive.len() {
                let mut member = archive.by_index(i).unwrap();
                let Some(rel) = member.enclosed_name() else {
                    continue;
                };
                if member.is_dir() || rel == Path::new("images/cover.jpg") {
                    continue;
                }
                let target = dest_root.join(&rel);
                if let Some(parent) = target.parent() {
                    std::fs::create_dir_all(parent).unwrap();
                }
                let mut bytes = Vec::new();
                member.read_to_end(&mut bytes).unwrap();
                std::fs::write(&target, &bytes).unwrap();
            }
            assert!(!dest_root.join("images/cover.jpg").exists());
            unpacked += 1;
        }
        unpacked
    }

    let tmp = tempfile::tempdir().unwrap();
    let packages_dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../market/packages");
    let macos_built_in = tmp
        .path()
        .join("BetterEffects.app/Contents/Resources/market/built-in");
    let windows_built_in = tmp.path().join("BetterEffects-win/market/built-in");

    assert_eq!(
        stage_official_packages_without_cover(&packages_dir, &macos_built_in),
        19
    );
    assert_eq!(
        stage_official_packages_without_cover(&packages_dir, &windows_built_in),
        19
    );

    let expected_script_plugins = [
        "org.bae.controller",
        "org.bae.loop-keys",
        "org.bae.quick-fade",
        "org.bae.snap-to-pixels",
        "org.bae.stagger",
    ];
    let expected_commands = [
        "plugin.org.bae.controller.make",
        "plugin.org.bae.loop-keys.cycle",
        "plugin.org.bae.loop-keys.ping-pong",
        "plugin.org.bae.loop-keys.stop",
        "plugin.org.bae.quick-fade.both",
        "plugin.org.bae.quick-fade.in",
        "plugin.org.bae.quick-fade.out",
        "plugin.org.bae.snap-to-pixels.grid",
        "plugin.org.bae.snap-to-pixels.pixels",
        "plugin.org.bae.stagger.down",
        "plugin.org.bae.stagger.random",
        "plugin.org.bae.stagger.up",
    ];

    for built_in in [&macos_built_in, &windows_built_in] {
        let bindings = Arc::new(RecordedBindings::default());
        let mut builder = AppBuilder::new();
        builder.insert_resource::<Arc<dyn ScriptBindings>>(bindings.clone());
        builder.add_module(PluginModule);
        let mut app = builder.build();
        let runtime = app.resource::<PluginRuntime>().unwrap().clone();
        let loaded = runtime.load_dirs(&[PluginDir::new(built_in, Scope::BuiltIn)]);
        assert!(
            runtime.problems().is_empty(),
            "unexpected built-in plugin load problems in {}: {:?}",
            built_in.display(),
            runtime.problems()
        );
        assert_eq!(loaded.len(), 19, "loaded plugins: {loaded:?}");

        // 10 WGSL effects.
        let effects_count =
            runtime.with_host(|h| h.plugins().filter(|p| !p.effects.is_empty()).count());
        assert_eq!(effects_count, 10);

        // 3 preset packs with 34 total presets, all files present on disk.
        let presets = runtime.presets();
        let preset_plugins: BTreeSet<&str> = presets.iter().map(|p| p.plugin.as_str()).collect();
        assert_eq!(
            preset_plugins,
            BTreeSet::from(["org.bae.entrances", "org.bae.loops", "org.bae.text-motion"])
        );
        assert_eq!(presets.len(), 34, "presets: {presets:?}");
        assert!(presets.iter().all(|p| p.path.is_file()));

        // All 5 script plugins keep ProjectAccess::Write and register all 12 commands.
        runtime.with_host(|h| {
            for plugin_id in expected_script_plugins {
                let plugin = h
                    .get(plugin_id)
                    .unwrap_or_else(|| panic!("missing script plugin {plugin_id}"));
                assert_eq!(plugin.scope, Scope::BuiltIn);
                assert_eq!(
                    plugin.package.manifest.permissions.project,
                    Some(bae_script::ProjectAccess::Write),
                    "expected write access for {plugin_id}"
                );
            }
        });
        let scripts = runtime.scripts();
        let actual_script_ids: BTreeSet<&str> =
            scripts.iter().map(|s| s.info.id.as_str()).collect();
        assert_eq!(
            actual_script_ids,
            BTreeSet::from(expected_commands),
            "registered script menu entries mismatch"
        );
        let cmd_registry = app.registry::<dyn DynCommand>();
        let cmd_snapshot = cmd_registry.snapshot();
        for cmd_id in expected_commands {
            assert!(
                cmd_snapshot.get(cmd_id).is_some(),
                "script command {cmd_id} missing from DynCommand registry"
            );
        }

        // 1 project template (`org.bae.lower-thirds`) registered for File > New > From Template.
        let templates = runtime.templates();
        assert_eq!(templates.len(), 1, "templates: {templates:?}");
        assert_eq!(templates[0].plugin, "org.bae.lower-thirds");
        assert_eq!(templates[0].name, "Lower Thirds");
        assert!(templates[0].path.is_file());
        let recorded_templates = bindings.templates.lock().unwrap();
        assert_eq!(
            recorded_templates.get("org.bae.lower-thirds").map(Vec::len),
            Some(1)
        );
    }

    // The exact same cover-less package must still fail `Package::load` (`bae plugin check`) and
    // non-BuiltIn (`Scope::User`) loading.
    let coverless = DirSource::new(macos_built_in.join("org.bae.controller"));
    let check_err = Package::load(&coverless)
        .expect_err("Package::load must reject a cover-less package for bae plugin check");
    assert!(
        check_err
            .iter()
            .any(|d| d.message.contains("images/cover.jpg")),
        "expected missing cover diagnostic, got: {check_err:?}"
    );
    let mut user_host = PluginHost::default();
    let mut regs = EffectRegistries::default();
    let user_err = user_host
        .load_from(&coverless, Scope::User, &mut regs)
        .expect_err("Scope::User must reject a cover-less package");
    assert!(
        matches!(user_err, LoadError::Invalid(ref diags) if diags.iter().any(|d| d.message.contains("images/cover.jpg"))),
        "expected invalid missing cover under Scope::User, got: {user_err:?}"
    );

    // Narrow exemption check: if `plugin.icon` shares a path with `market.cover`, omitting that
    // file must still fail even under `Package::load_builtin`.
    let shared_icon_manifest = r#"schema_version = 1
[plugin]
id = "com.example.shared-icon"
version = "1.0.0"
api = "0.1"
name = "Shared Icon"
icon = "images/cover.jpg"

[market]
category = "color"
about = "Shared icon and cover path"
cover = "images/cover.jpg"

[[effect]]
id = "tint"
name = "Tint"
category = "Color Correction"
implementation = "wgsl"
shader = "tint.wgsl"
"#;
    let shared_icon_pkg = MemorySource::new("shared-icon")
        .with_file("bae-plugin.toml", shared_icon_manifest)
        .with_file("tint.wgsl", SHADER);
    let icon_err = Package::load_builtin(&shared_icon_pkg)
        .expect_err("missing plugin.icon must still fail even if it matches market.cover");
    assert!(
        icon_err
            .iter()
            .any(|d| d.message.contains("images/cover.jpg")),
        "expected missing icon diagnostic, got: {icon_err:?}"
    );
}
