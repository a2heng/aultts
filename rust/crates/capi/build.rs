fn main() {
    if std::env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("android") {
        // AAssetManager_* (NDK asset manager) lives in libandroid.
        println!("cargo:rustc-link-lib=android");
    }
}
