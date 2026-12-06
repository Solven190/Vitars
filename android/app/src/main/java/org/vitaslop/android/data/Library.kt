package org.vitaslop.android.data

import com.google.gson.Gson
import com.google.gson.annotations.SerializedName
import java.io.File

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
            if (meta.exists()) {
                try {
                    val info = gson.fromJson(meta.readText(), TitleInfo::class.java)
                    if (info != null) out.add(info)
                } catch (e: Exception) {
                    out.add(TitleInfo(titleId = child.name, title = child.name))
                }
            } else {
                out.add(TitleInfo(titleId = child.name, title = child.name))
            }
        }
        return out
    }

    fun addTitle(titleId: String, title: String): TitleInfo {
        val dir = gameDir(titleId)
        if (!dir.exists()) dir.mkdirs()
        val info = TitleInfo(titleId = titleId, title = title)
        File(dir, "meta.json").writeText(gson.toJson(info))
        return info
    }

    fun removeTitle(titleId: String) {
        gameDir(titleId).deleteRecursively()
        File(filesDir, "titles/$titleId.json").delete()
    }
}
