plugins {
    id("com.android.application")
    id("org.jetbrains.kotlin.plugin.compose")
    id("org.jetbrains.kotlin.plugin.serialization")
}

abstract class BuildHelper : Exec() {
    @get:OutputDirectory abstract val libraries: DirectoryProperty
}
abstract class BuildMortal : Exec() {
    @get:OutputDirectory abstract val libraries: DirectoryProperty
    @get:OutputDirectory abstract val models: DirectoryProperty
}
val helperSources = rootProject.layout.projectDirectory.dir("helper")
val architectures = mapOf("arm64-v8a" to "aarch64-linux-android", "armeabi-v7a" to "armv7a-linux-androideabi")
val minimumApi = 26

android {
    namespace = "io.github.chorusfruit.majsoulmax"
    compileSdk = 37
    buildToolsVersion = "37.0.0"
    ndkVersion = "29.0.14206865"

    defaultConfig {
        minSdk = minimumApi
        targetSdk = 37
        versionCode = 10014
        versionName = "1.0.0-test.15"
        ndk {
            abiFilters += architectures.keys
        }
    }

    externalNativeBuild {
        cmake {
            path = file("src/main/cpp/CMakeLists.txt")
            version = "3.22.1"
        }
    }
    buildFeatures { compose = true }
    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }
    packaging {
        resources.merges += "META-INF/xposed/*"
    }
    testOptions.unitTests.isIncludeAndroidResources = true
}

// Build an ordinary JNI library with the same NDK and minimum API as the native module.
// Load this library only on first use.
val ndkRoot = androidComponents.sdkComponents.ndkDirectory
val mortalDir = layout.buildDirectory.dir("generated/mortal")
val hostEncoder = mortalDir.map { it.dir("encoder/target/release") }
val mortalTask = tasks.register<BuildMortal>("buildMortal") {
    inputs.files(rootProject.fileTree("mortal") {
        include("Cargo.toml", "Cargo.lock", "lib.rs", "prepare.py", "sanma.onnx")
    })
    inputs.property("ndk", android.ndkVersion!!)
    if (System.getProperty("os.name") == "Linux") {
        outputs.file(hostEncoder.map { it.file("libmortal_encoder.so") })
        outputs.file(hostEncoder.map { it.file("libsanma_encoder.so") })
    }
    val prepare = rootProject.file("mortal/prepare.py")
    doFirst {
        commandLine("python3", prepare, mortalDir.get().asFile, ndkRoot.get().asFile,
            libraries.get().asFile, models.get().asFile)
    }
}
val helperTasks = architectures.map { (abi, compiler) ->
    tasks.register<BuildHelper>("buildMahjongHelper" + abi.replace("-", "")) {
        libraries.set(layout.buildDirectory.dir("generated/helper/$abi/jniLibs"))
        val output = libraries.file("$abi/libmahjonghelper.so")
        inputs.dir(helperSources)
        inputs.property("androidApi", minimumApi)
        inputs.property("ndk", android.ndkVersion!!)
        workingDir(helperSources)
        environment("CGO_ENABLED", "1")
        environment("GOOS", "android")
        environment("GOARCH", if (abi == "arm64-v8a") "arm64" else "arm")
        if (abi == "armeabi-v7a") environment("GOARM", "7")
        doFirst {
            val host = ndkRoot.get().asFile.resolve("toolchains/llvm/prebuilt").listFiles()!!.single { it.isDirectory }
            val suffix = if (host.name.startsWith("windows")) ".cmd" else ""
            environment("CC", host.resolve("bin/$compiler$minimumApi-clang$suffix").absolutePath)
        }
        commandLine("go", "build", "-mod=readonly", "-buildmode=c-shared", "-trimpath", "-buildvcs=false",
            "-ldflags=-s -w -extldflags=-Wl,-z,max-page-size=16384,-soname,libmahjonghelper.so", "-o", output.get().asFile, ".")
    }
}
androidComponents.onVariants { variant ->
    variant.sources.jniLibs?.addGeneratedSourceDirectory(mortalTask, BuildMortal::libraries)
    variant.sources.assets?.addGeneratedSourceDirectory(mortalTask, BuildMortal::models)
    helperTasks.forEach { task ->
        variant.sources.jniLibs?.addGeneratedSourceDirectory(task, BuildHelper::libraries)
    }
}

dependencies {
    compileOnly("io.github.libxposed:api:102.0.0")
    implementation("io.github.libxposed:service:102.0.0")
    implementation("org.jetbrains.kotlinx:kotlinx-serialization-json:1.9.0")
    implementation(platform("androidx.compose:compose-bom:2025.12.01"))
    implementation("androidx.compose.material3:material3")
    implementation("androidx.compose.material:material-icons-core:1.7.8")
    implementation("androidx.activity:activity-compose:1.12.2")
    implementation("com.microsoft.onnxruntime:onnxruntime-android:1.23.2")
    testRuntimeOnly("com.microsoft.onnxruntime:onnxruntime:1.23.2")

    testImplementation("io.github.libxposed:api:102.0.0")
    testImplementation("junit:junit:4.13.2")
    testImplementation("org.robolectric:robolectric:4.18.1")
    testImplementation("androidx.compose.ui:ui-test-junit4")
}

// Exercise the actual JNI boundary from the Linux Robolectric test process.
if (System.getProperty("os.name") == "Linux") {
    val hostDir = layout.buildDirectory.dir("helper/host")
    val hostHelper = tasks.register<Exec>("buildHostHelper") {
        val include = file(System.getProperty("java.home")).resolve("include")
        val output = hostDir.map { it.file("libmahjonghelper.so") }
        inputs.dir(helperSources)
        outputs.file(output)
        workingDir(helperSources)
        environment("CGO_ENABLED", "1")
        environment("CGO_CFLAGS", "\"-I$include\" \"-I$include/linux\"")
        commandLine("go", "build", "-mod=readonly", "-tags", "helperjni", "-buildmode=c-shared",
            "-trimpath", "-buildvcs=false", "-o", output.get().asFile, ".")
    }
    tasks.withType<Test>().configureEach {
        dependsOn(hostHelper, mortalTask)
        systemProperty("java.library.path", listOf(hostDir, hostEncoder).joinToString(File.pathSeparator) {
            it.get().asFile.absolutePath
        })
    }
}
