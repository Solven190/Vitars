package org.vitaslop.android.data

import android.util.Log
import com.google.gson.Gson
import com.google.gson.annotations.SerializedName
import java.io.File

private const val TAG = "LibraryStore"

// Library entry: one title in the library.
data class TitleInfo(
    @SerializedName("titleId") val titleId: String,
    @SerializedName("title") val title: String,
    @SerializedName("appVersion") val appVersion: String = "",
    @SerializedName("bytes") val bytes: Long = 0
)

// Library store: library/<TITLE_ID>/meta.json, saves kept under saves/.
class LibraryStore(private val filesDir: File) {
    private val gson = Gson()

    fun libraryDir(): File {
        val dir = File(filesDir, "library")
        if (!dir.exists()) dir.mkdirs()
        return dir
    }

    fun gameDir(titleId: String): File = File(libraryDir(), titleId)

    fun saveRoot(): File {
        val dir = File(filesDir, "saves")
        if (!dir.exists()) dir.mkdirs()
        return dir
    }

    fun listTitles(): List<TitleInfo> {
        val dir = libraryDir()
        val out = mutableListOf<TitleInfo>()
        val children = dir.listFiles() ?: return out
        for (child in children.sortedBy { it.name }) {
            if (!child.isDirectory) continue
            val meta = File(child, "meta.json")
            val manifest = File(child, "vitaslop-dump.txt")
            val hasManifest = manifest.exists() && manifest.length() > 0
            if (meta.exists()) {
                val info = try {
                    gson.fromJson(meta.readText(), TitleInfo::class.java)
                        ?.takeIf { it.titleId.isNotEmpty() && it.title.isNotEmpty() }
                } catch (e: Exception) {
                    Log.w(TAG, "Failed to parse meta.json for ${child.name}", e)
                    null
                }
                if (info != null) {
                    out.add(if (info.titleId != child.name) info.copy(titleId = child.name) else info)
                } else {
                    out.add(TitleInfo(titleId = child.name, title = child.name))
                }
            } else if (hasManifest) {
                out.add(TitleInfo(titleId = child.name, title = child.name))
            }
        }
        return out
    }

    fun addTitle(titleId: String, title: String, appVersion: String = "", bytes: Long = 0): TitleInfo {
        val dir = gameDir(titleId)
        if (!dir.exists()) dir.mkdirs()
        val info = TitleInfo(
            titleId = titleId,
            title = title,
            appVersion = appVersion,
            bytes = bytes
        )
        writeTextAtomic(File(dir, "meta.json"), gson.toJson(info))
        return info
    }

    // Cover art file for a title, when the import wrote one.
    fun coverFile(titleId: String): File? {
        val icon = File(gameDir(titleId), "icon0.png")
        return if (icon.exists()) icon else null
    }

    fun removeTitle(titleId: String) {
        gameDir(titleId).deleteRecursively()
        File(filesDir, "titles/$titleId.json").delete()
    }
}
