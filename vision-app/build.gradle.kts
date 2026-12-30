plugins {
    alias(libs.plugins.android.application)
}

android {
    namespace = "dev.ondeviceai.vision"
    compileSdk = 36

    defaultConfig {
        applicationId = "dev.ondeviceai.vision"
        minSdk = 26
        targetSdk = 36
        versionCode = 1
        versionName = "1.0"
        ndk.abiFilters += "arm64-v8a"
    }

    buildTypes {
        release {
            // Benchmark the release build: debuggable apps run slower Kotlin code.
            // The debug key is enough because this app is only installed over adb.
            signingConfig = signingConfigs.getByName("debug")
            isMinifyEnabled = false
        }
    }

    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }

    packaging.jniLibs.pickFirsts += "**/libc++_shared.so"
    lint.abortOnError = true
}

dependencies {
    implementation(project(":bench-core"))
    implementation(libs.litert)
    implementation(libs.executorch)
    implementation(libs.onnxruntime)
}
