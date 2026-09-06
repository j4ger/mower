package dev.j4ger.mower.core

import uniffi.mower_core.Mower
import uniffi.mower_core.coreVersion

/** Rust 核心的唯一入口：Kotlin 侧不直接 import uniffi 包。 */
object MowerCore {
    val version: String by lazy { coreVersion() }

    fun newCore(): Mower = Mower()
}
