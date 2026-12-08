package org.vitaslop.android.data

import android.system.Os
import android.system.OsConstants
import android.util.Log
import com.google.gson.Gson
import com.google.gson.annotations.SerializedName
import java.io.ByteArrayOutputStream
import java.io.File
import java.io.FileInputStream
import java.io.FileOutputStream
import java.io.IOException
import java.io.InputStream
import java.io.OutputStream
import java.util.zip.ZipEntry
import java.util.zip.ZipException
import java.util.zip.ZipFile

private const val TAG = "LibraryStore"

// Library entry: one title in the library.
data class TitleInfo(
    @SerializedName("titleId") val titleId: String,
    @SerializedName("title") val title: String,
    @SerializedName("appVersion") val appVersion: String = "",
    @SerializedName("bytes") val bytes: Long = 0
)

// Save data state for one title.
data class SaveInfo(val bytes: Long, val modifiedMillis: Long)

// Save import refusal: the picked file is not this title's save container.
class SaveImportException(val wrongTitle: Boolean) : IOException(
    if (wrongTitle) "save container belongs to another title" else "invalid save container"
)

// Library store: library/<TITLE_ID>/meta.json, saves kept under saves/.
class LibraryStore(private val filesDir: File) {
    private val gson = Gson()

    fun libraryDir(): File {
        val dir = File(filesDir, "library")
        if (!dir.exists()) dir.mkdirs()
        return dir
    }

    fun gameDir(titleId: String): File {
        requireValidTitleId(titleId)
        return File(libraryDir(), titleId)
    }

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
            if (!child.isDirectory || child.name.startsWith(".")) continue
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
        require(dir.isDirectory) { "imported title directory is missing" }
        val existing = try {
            gson.fromJson(File(dir, "meta.json").readText(), TitleInfo::class.java)
        } catch (e: Exception) {
            null
        }
        val info = TitleInfo(
            titleId = titleId,
            title = title.takeIf { it.isNotBlank() && it != titleId } ?: existing?.title ?: title,
            appVersion = appVersion.ifBlank { existing?.appVersion ?: "" },
            bytes = if (bytes > 0) bytes else existing?.bytes ?: 0
        )
        writeTextAtomic(File(dir, "meta.json"), gson.toJson(info))
        return info
    }

    // Cover art file for a title, when the import wrote one.
    fun coverFile(titleId: String): File? {
        val icon = File(gameDir(titleId), "icon0.png")
        return if (icon.exists()) icon else null
    }

    // Save state for a title, or null when it has never saved.
    fun saveInfo(titleId: String): SaveInfo? = synchronized(saveLock) {
        val dir = saveDir(titleId, create = false) ?: return null
        recoverSave(dir)
        val file = File(dir, SAVE_FILE)
        if (!file.isFile) return null
        requireConfinedFile(dir, file)
        SaveInfo(bytes = file.length(), modifiedMillis = file.lastModified())
    }

    // Copy the save container out. The stored copy is never modified.
    fun exportSave(titleId: String, output: OutputStream) {
        synchronized(saveLock) {
            val dir = saveDir(titleId, create = false) ?: throw IOException("no save data")
            recoverSave(dir)
            val file = File(dir, SAVE_FILE)
            if (!file.isFile) throw IOException("no save data")
            requireConfinedFile(dir, file)
            FileInputStream(file).use { input -> input.copyTo(output) }
            output.flush()
        }
    }

    // Replace the save container with a picked one. The picked bytes land in
    // staging and are validated there first, so a refused or failed import
    // leaves the stored save untouched. The swap keeps the previous container
    // as .old until the new one is in place, like the game import.
    fun importSave(titleId: String, input: InputStream) {
        synchronized(saveLock) {
            val dir = saveDir(titleId, create = true) ?: throw IOException("cannot create save directory")
            recoverSave(dir)
            val staging = File(dir, "$SAVE_FILE.importing-${System.nanoTime()}")
            try {
                FileOutputStream(staging).use { output ->
                    input.copyTo(output)
                    output.flush()
                    output.fd.sync()
                }
                if (staging.length() == 0L) throw SaveImportException(wrongTitle = false)
                validateSaveContainer(staging, titleId)
                val main = File(dir, SAVE_FILE)
                val old = File(dir, "$SAVE_FILE.old")
                if (old.exists() && !old.deleteRecursively()) {
                    throw IOException("cannot clear the previous save backup")
                }
                val hadSave = main.exists()
                if (hadSave && !main.renameTo(old)) {
                    throw IOException("cannot set the current save aside")
                }
                syncSaveDirectory(dir)
                if (!staging.renameTo(main)) {
                    if (hadSave) {
                        old.renameTo(main)
                        syncSaveDirectory(dir)
                    }
                    throw IOException("cannot put the imported save in place")
                }
                syncSaveDirectory(dir)
                if (old.exists() && !old.deleteRecursively()) {
                    Log.w(TAG, "Failed to remove the previous save container for $titleId")
                } else {
                    syncSaveDirectory(dir)
                }
            } finally {
                if (staging.exists()) staging.delete()
            }
        }
    }

    // Delete the save container and any recovery copy beside it.
    fun clearSave(titleId: String) {
        synchronized(saveLock) {
            val dir = saveDir(titleId, create = false) ?: return
            var cleared = true
            for (name in listOf(SAVE_FILE, "$SAVE_FILE.old")) {
                val file = File(dir, name)
                if (file.exists() && !file.deleteRecursively()) cleared = false
            }
            dir.listFiles()
                ?.filter { it.name.startsWith("$SAVE_FILE.importing-") }
                ?.forEach { if (!it.delete()) cleared = false }
            syncSaveDirectory(dir)
            if (!cleared) throw IOException("cannot delete the save data")
        }
    }

    // Confined saves/<titleId> directory, or null when absent and not created.
    private fun saveDir(titleId: String, create: Boolean): File? {
        requireValidTitleId(titleId)
        val root = saveRoot()
        val dir = File(root, titleId)
        if (!dir.exists()) {
            if (!create) return null
            if (!dir.mkdirs() && !dir.isDirectory) throw IOException("cannot create save directory")
        }
        if (!dir.isDirectory || dir.canonicalFile.parentFile != root.canonicalFile) {
            throw IOException("save directory is outside the saves folder")
        }
        return dir
    }

    fun removeTitle(titleId: String) {
        gameDir(titleId).deleteRecursively()
        File(filesDir, "titles/$titleId.json").delete()
    }
}

private const val SAVE_FILE = "gamedata.zip"
private const val SAVE_FORMAT = 1
private const val MAX_SAVE_ENTRIES = 100_000
private const val MAX_SAVE_ENTRY_NAME = 4096
private const val MAX_SAVE_SIDECAR_BYTES = 16L * 1024 * 1024

// One lock for all save operations.
private val saveLock = Any()

private fun requireValidTitleId(titleId: String) {
    require(
        titleId.length in 1..64 &&
            titleId.all { it.isLetterOrDigit() && it.code < 128 || it == '_' || it == '-' }
    ) { "invalid title id" }
}

// The stored container itself must sit directly in the title's save folder.
private fun requireConfinedFile(dir: File, file: File) {
    if (file.canonicalFile.parentFile != dir.canonicalFile) {
        throw IOException("save data is outside the saves folder")
    }
}

// Recover a swap interrupted by process death and clear orphan staging.
private fun recoverSave(dir: File) {
    val main = File(dir, SAVE_FILE)
    val old = File(dir, "$SAVE_FILE.old")
    if (!main.exists() && old.isFile) {
        if (old.renameTo(main)) syncSaveDirectory(dir)
    } else if (main.exists() && old.exists()) {
        if (old.deleteRecursively()) syncSaveDirectory(dir)
    }
    dir.listFiles()
        ?.filter { it.name.startsWith("$SAVE_FILE.importing-") }
        ?.forEach { it.delete() }
}

// Directory fsync: makes a rename durable.
private fun syncSaveDirectory(dir: File) {
    try {
        val fd = Os.open(dir.absolutePath, OsConstants.O_RDONLY, 0)
        try {
            Os.fsync(fd)
        } finally {
            Os.close(fd)
        }
    } catch (e: Exception) {
        Log.w(TAG, "Failed to sync save directory ${dir.name}", e)
    }
}

// Validate a picked container the way the runtime restores one: a readable
// zip, confined entry paths, no duplicates, and every guest file, directory,
// stat and slot on a persisted mount (savedata or ux0:). Anything else is
// refused whole, before the stored save is touched. Unknown entries are
// allowed so a newer container still imports, as the runtime allows.
private fun validateSaveContainer(file: File, titleId: String) {
    fun invalid(): Nothing = throw SaveImportException(wrongTitle = false)
    val sidecars = mutableMapOf<String, ByteArray>()
    val seenNames = mutableSetOf<String>()
    val seenKeys = mutableSetOf<String>()
    var recognised = 0
    try {
        ZipFile(file).use { zip ->
            val entries = zip.entries()
            var count = 0
            while (entries.hasMoreElements()) {
                val entry = entries.nextElement()
                count++
                if (count > MAX_SAVE_ENTRIES) invalid()
                val name = entry.name
                if (name.length > MAX_SAVE_ENTRY_NAME) invalid()
                if (entry.method != ZipEntry.STORED && entry.method != ZipEntry.DEFLATED) invalid()
                if (!seenNames.add(name)) invalid()
                val isDirectory = name.endsWith("/")
                validateEntryPath(if (isDirectory) name.trimEnd('/') else name)
                if (isDirectory) continue
                val capture = name in SAVE_SIDECARS
                val bytes = readEntry(zip, entry, if (capture) MAX_SAVE_SIDECAR_BYTES else null)
                when {
                    name.startsWith("files/") -> {
                        val key = vfsKey(unescapeKey(name.removePrefix("files/")))
                        if (key.isEmpty() || !isPersistedMount(key)) invalid()
                        if (!seenKeys.add(key)) invalid()
                        recognised++
                    }
                    capture -> {
                        sidecars[name] = bytes ?: invalid()
                        recognised++
                    }
                    name == "safememory.bin" -> recognised++
                }
            }
        }
    } catch (e: SaveImportException) {
        throw e
    } catch (e: ZipException) {
        invalid()
    } catch (e: IOException) {
        invalid()
    }
    if (recognised == 0) invalid()
    sidecars["README.txt"]?.let { validateReadme(it, titleId) }
    sidecars["dirs.txt"]?.let { bytes ->
        for (line in String(bytes, Charsets.UTF_8).lines()) {
            val key = vfsKey(line.trim())
            if (key.isNotEmpty() && !isPersistedMount(key)) invalid()
        }
    }
    sidecars["originals.txt"]?.let { bytes ->
        for (line in String(bytes, Charsets.UTF_8).lines()) {
            val key = vfsKey(line.substringBefore('\t'))
            if (key.isNotEmpty() && !isPersistedMount(key)) invalid()
        }
    }
    sidecars["stats.bin"]?.let { validateStats(it) }
    sidecars["slots.bin"]?.let { validateSlots(it) }
    sidecars["trophies.bin"]?.let { validateTrophies(it) }
}

private val SAVE_SIDECARS = setOf(
    "README.txt", "dirs.txt", "originals.txt", "stats.bin", "slots.bin", "trophies.bin"
)

// Read one entry to its end so a truncated or corrupt entry is refused.
// Captured sidecars are returned; other entries are only counted through.
private fun readEntry(zip: ZipFile, entry: ZipEntry, captureLimit: Long?): ByteArray? {
    val input = zip.getInputStream(entry) ?: throw SaveImportException(wrongTitle = false)
    input.use { stream ->
        val captured = if (captureLimit != null) ByteArrayOutputStream() else null
        val buffer = ByteArray(8192)
        var total = 0L
        while (true) {
            val read = stream.read(buffer)
            if (read < 0) break
            total += read
            if (captureLimit != null && total > captureLimit) {
                throw SaveImportException(wrongTitle = false)
            }
            captured?.write(buffer, 0, read)
        }
        if (entry.size >= 0 && total != entry.size) {
            throw SaveImportException(wrongTitle = false)
        }
        return captured?.toByteArray()
    }
}

// A container entry must be a plain relative path below the archive root.
private fun validateEntryPath(path: String) {
    if (
        path.isEmpty() || path.startsWith("/") || path.endsWith("/") ||
            path.contains('\\') || path.contains('\u0000') ||
            path.split('/').any { it.isEmpty() || it == "." || it == ".." }
    ) {
        throw SaveImportException(wrongTitle = false)
    }
}

// The README names the format and the title the container was written for.
private fun validateReadme(bytes: ByteArray, titleId: String) {
    var sawFormat = false
    for (line in String(bytes, Charsets.UTF_8).lines()) {
        val trimmed = line.trim()
        if (trimmed.startsWith("vitaslop game data, format ")) {
            sawFormat = true
            val format = trimmed.removePrefix("vitaslop game data, format ").trim().toIntOrNull()
            if (format == null || format > SAVE_FORMAT) {
                throw SaveImportException(wrongTitle = false)
            }
        } else if (trimmed.startsWith("title:")) {
            val owner = trimmed.removePrefix("title:").trim()
            if (owner.isNotEmpty() && !owner.equals(titleId, ignoreCase = true)) {
                throw SaveImportException(wrongTitle = true)
            }
        }
    }
    if (!sawFormat) throw SaveImportException(wrongTitle = false)
}

// stats.bin records: key, flags, mode, attr, three 16-byte times.
private fun validateStats(bytes: ByteArray) {
    val cursor = SidecarCursor(bytes)
    while (!cursor.done()) {
        val key = vfsKey(cursor.text())
        cursor.skip(1 + 4 + 4 + 3 * 16)
        if (key.isEmpty() || !isPersistedMount(key)) {
            throw SaveImportException(wrongTitle = false)
        }
    }
}

// slots.bin records: mount, slot id, param blob.
private fun validateSlots(bytes: ByteArray) {
    val cursor = SidecarCursor(bytes)
    while (!cursor.done()) {
        val mount = vfsKey(cursor.text())
        cursor.skip(4)
        cursor.skip(cursor.length())
        if (!isPersistedMount(mount)) throw SaveImportException(wrongTitle = false)
    }
}

// trophies.bin records: communication id, then id and tick pairs.
private fun validateTrophies(bytes: ByteArray) {
    val cursor = SidecarCursor(bytes)
    while (!cursor.done()) {
        cursor.text()
        val count = cursor.length()
        if (count > cursor.remaining() / 12) throw SaveImportException(wrongTitle = false)
        cursor.skip(count * 12)
    }
}

// Bounds-checked reader over a binary sidecar.
private class SidecarCursor(private val bytes: ByteArray) {
    private var at = 0

    fun done(): Boolean = at >= bytes.size

    fun remaining(): Int = bytes.size - at

    fun length(): Int {
        if (remaining() < 4) throw SaveImportException(wrongTitle = false)
        val value = (bytes[at].toInt() and 0xFF) or
            ((bytes[at + 1].toInt() and 0xFF) shl 8) or
            ((bytes[at + 2].toInt() and 0xFF) shl 16) or
            ((bytes[at + 3].toInt() and 0xFF) shl 24)
        at += 4
        if (value < 0) throw SaveImportException(wrongTitle = false)
        return value
    }

    fun text(): String {
        val size = length()
        if (size > remaining()) throw SaveImportException(wrongTitle = false)
        val value = String(bytes, at, size, Charsets.UTF_8)
        at += size
        return value
    }

    fun skip(count: Int) {
        if (count < 0 || count > remaining()) throw SaveImportException(wrongTitle = false)
        at += count
    }
}

// Guest key normalisation, mirroring the runtime: app0: stripped, mount
// canonicalised, dot segments resolved inside the mount, ASCII lowercased.
private fun vfsKey(path: String): String {
    var stripped = path
    if (stripped.length >= 5 && stripped.substring(0, 5).equals("app0:", ignoreCase = true)) {
        stripped = stripped.substring(5).removePrefix("/")
    }
    stripped = stripped.replace('\\', '/')
    val colon = stripped.indexOf(':')
    val mount: String
    val rest: String
    if (colon >= 0 && !stripped.substring(0, colon).contains('/')) {
        mount = stripped.substring(0, colon + 1)
        rest = stripped.substring(colon + 1)
    } else {
        mount = ""
        rest = stripped
    }
    val segments = mutableListOf<String>()
    for (segment in rest.split('/')) {
        when (segment) {
            "", "." -> Unit
            ".." -> if (segments.isNotEmpty()) segments.removeAt(segments.lastIndex)
            else -> segments.add(segment)
        }
    }
    val key = StringBuilder(asciiLower(mount))
    if (segments.isNotEmpty()) {
        if (key.isNotEmpty()) key.append('/')
        key.append(segments.joinToString("/"))
    }
    return asciiLower(key.toString())
}

// Persisted mounts, as the runtime defines them.
private fun isPersistedMount(key: String): Boolean =
    key.startsWith("savedata") || key.startsWith("ux0:")

// Container escaping for guest keys: %3A is the mount colon, %25 a percent.
private fun unescapeKey(name: String): String =
    name.replace("%3A", ":").replace("%25", "%")

private fun asciiLower(text: String): String {
    val out = StringBuilder(text.length)
    for (char in text) {
        out.append(if (char in 'A'..'Z') char + 32 else char)
    }
    return out.toString()
}
