plugins {
    alias(libs.plugins.android.application)
}

android {
    namespace = "com.example.depthpro2android"
    compileSdk {
        version = release(37)
    }

    defaultConfig {
        applicationId = "com.example.depthpro2android"
        minSdk = 24
        targetSdk = 37
        versionCode = 1
        versionName = "1.0"

        testInstrumentationRunner = "androidx.test.runner.AndroidJUnitRunner"

        // 1. 只编译 arm64-v8a
        ndk {
            abiFilters += listOf("arm64-v8a")
        }

        // 2. 强制 C++ / MNN 开启 Release (-O3) 优化，避免 Debug 模式拖慢十几倍
        externalNativeBuild {
            cmake {
                arguments += "-DCMAKE_BUILD_TYPE=Release"
            }
        }
    }

    // 3. 后面打包 .mnn 模型时不压缩，防止加载失败
    androidResources {
        noCompress += "mnn"
    }

    // 4. 强制解压 .so 到 nativeLibraryDir，确保 Hexagon DSP 能加载 libQnnHtpV73Skel.so
    packaging {
        jniLibs {
            useLegacyPackaging = true
        }
    }

    buildTypes {
        release {
            optimization {
                enable = true
                packageScope = setOf("androidx.**", "kotlin.**", "kotlinx.**")
            }
        }
    }
    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_11
        targetCompatibility = JavaVersion.VERSION_11
    }
    externalNativeBuild {
        cmake {
            path = file("src/main/cpp/CMakeLists.txt")
            version = "3.22.1"
        }
    }
    buildFeatures {
        viewBinding = true
    }
}

dependencies {
    implementation(libs.androidx.appcompat)
    implementation(libs.androidx.constraintlayout)
    implementation(libs.androidx.core.ktx)
    implementation(libs.material)
    testImplementation(libs.junit)
    androidTestImplementation(libs.androidx.espresso.core)
    androidTestImplementation(libs.androidx.junit)
}