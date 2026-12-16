package org.vitars.android.data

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
import java.io.RandomAccessFile
import java.nio.file.Files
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

// Add-on record for one title.
data class AddonInfo(
    @SerializedName("titleId") val titleId: String = "",
    @SerializedName("dir") val dir: String = "",
    @SerializedName("contentId") val contentId: String = "",
    @SerializedName("title") val title: String = "",
    @SerializedName("version") val version: String = "",
    @SerializedName("sourceKind") val sourceKind: String = "",
    @SerializedName("bytes") val bytes: Long = 0,
    @SerializedName("files") val files: Int = 0,
    @SerializedName("importedAt") val importedAt: Long = 0,
    @SerializedName("disabled") val disabled: Boolean = false
)

// Official update record for one title.
data class UpdateInfo(
    @SerializedName("titleId") val titleId: String = "",
    @SerializedName("contentId") val contentId: String = "",
    @SerializedName("title") val title: String = "",
    @SerializedName("version") val version: String = "",
    @SerializedName("sourceKind") val sourceKind: String = "",
    @SerializedName("bytes") val bytes: Long = 0,
    @SerializedName("files") val files: Int = 0,
    @SerializedName("codeHash") val codeHash: String = "",
    @SerializedName("importedAt") val importedAt: Long = 0,
    @SerializedName("disabled") val disabled: Boolean = false
)

// rePatch record for one title.
data class RepatchInfo(
    @SerializedName("titleId") val titleId: String = "",
    @SerializedName("source") val source: String = "",
    @SerializedName("bytes") val bytes: Long = 0,
    @SerializedName("files") val files: Int = 0,
    @SerializedName("code") val code: List<String> = emptyList(),
    @SerializedName("addcont") val addcont: List<String> = emptyList(),
    @SerializedName("appFiles") val appFiles: Int = 0,
    @SerializedName("inferred") val inferred: List<String> = emptyList(),
    @SerializedName("codeHash") val codeHash: String = "",
    @SerializedName("importedAt") val importedAt: Long = 0,
    @SerializedName("disabled") val disabled: Boolean = false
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
            val manifest = File(child, "vitars-dump.txt")
            val legacyManifest = File(child, "vitaslop-dump.txt")
            val hasManifest = (manifest.exists() && manifest.length() > 0) ||
                (legacyManifest.exists() && legacyManifest.length() > 0)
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


    fun filesRoot(): File = filesDir

    private fun contentDir(rootName: String, titleId: String): File {
        requireValidTitleId(titleId)
        val root = File(filesDir, rootName)
        requireNoSymlink(root)
        if (!root.exists()) root.mkdirs()
        val dir = File(root, titleId)
        requireNoSymlink(dir)
        if (!dir.exists()) dir.mkdirs()
        if (!dir.isDirectory || dir.canonicalFile.parentFile != root.canonicalFile) {
            throw IOException("content directory is outside its folder")
        }
        return dir
    }

    // A symlinked component would send a write or a recursive delete
    // outside the content folder, so it is refused before either.
    private fun requireNoSymlink(file: File) {
        if (Files.isSymbolicLink(file.toPath())) {
            throw IOException("content path is a symlink: ${file.name}")
        }
    }

    // The whole tree, for a recursive delete: a link inside it is refused
    // before anything is removed, never followed into its target.
    private fun requireNoSymlinkTree(dir: File) {
        requireNoSymlink(dir)
        if (!dir.isDirectory) return
        val stack = ArrayDeque<File>()
        stack.add(dir)
        while (stack.isNotEmpty()) {
            val children = stack.removeLast().listFiles()
                ?: throw IOException("cannot read content folder")
            for (child in children) {
                requireNoSymlink(child)
                if (child.isDirectory) stack.add(child)
            }
        }
    }

    // Existing content folder for a title, with no symlinked component.
    private fun checkedContentDir(rootName: String, titleId: String): File {
        requireValidTitleId(titleId)
        val root = File(filesDir, rootName)
        requireNoSymlink(root)
        val dir = File(root, titleId)
        requireNoSymlink(dir)
        return dir
    }

    fun listAddons(titleId: String): List<AddonInfo> {
        val dir = contentDir("addons", titleId)
        return (dir.listFiles() ?: emptyArray())
            .filter { it.isDirectory && !it.name.startsWith(".") }
            .mapNotNull { child ->
                try {
                    gson.fromJson(File(child, "addon.json").readText(), AddonInfo::class.java)
                        ?.takeIf { it.titleId == titleId && it.dir == child.name }
                } catch (e: Exception) {
                    null
                }
            }
            .sortedWith(compareBy({ it.title.lowercase() }, { it.dir }))
    }

    fun setAddonEnabled(titleId: String, dirName: String, enabled: Boolean) {
        require(dirName.length == 16 && dirName.all { it.isLetterOrDigit() && it.code < 128 })
        val dir = File(contentDir("addons", titleId), dirName)
        requireNoSymlink(dir)
        val file = File(dir, "addon.json")
        requireNoSymlink(file)
        requireNoSymlink(File(dir, "addon.json.tmp"))
        val addon = listAddons(titleId).firstOrNull { it.dir == dirName }
            ?: throw IOException("add-on not found")
        writeTextAtomic(file, gson.toJson(addon.copy(disabled = !enabled)))
    }

    fun removeAddon(titleId: String, dirName: String) {
        require(dirName.length == 16 && dirName.all { it.isLetterOrDigit() && it.code < 128 })
        val dir = File(contentDir("addons", titleId), dirName)
        requireNoSymlinkTree(dir)
        if (dir.exists() && !dir.deleteRecursively()) throw IOException("cannot remove add-on")
    }

    fun updateInfo(titleId: String): UpdateInfo? {
        requireValidTitleId(titleId)
        val dir = File(File(filesDir, "patch"), titleId)
        return try {
            gson.fromJson(File(dir, "update.json").readText(), UpdateInfo::class.java)
                ?.takeIf { it.titleId == titleId }
        } catch (e: Exception) {
            null
        }
    }

    fun setUpdateEnabled(titleId: String, enabled: Boolean) {
        val dir = checkedContentDir("patch", titleId)
        val file = File(dir, "update.json")
        requireNoSymlink(file)
        requireNoSymlink(File(dir, "update.json.tmp"))
        val info = updateInfo(titleId) ?: throw IOException("update not found")
        writeTextAtomic(file, gson.toJson(info.copy(disabled = !enabled)))
    }

    fun removeUpdate(titleId: String) {
        val dir = checkedContentDir("patch", titleId)
        requireNoSymlinkTree(dir)
        if (dir.exists() && !dir.deleteRecursively()) throw IOException("cannot remove update")
    }

    fun repatchInfo(titleId: String): RepatchInfo? {
        requireValidTitleId(titleId)
        val dir = File(File(filesDir, "repatch"), titleId)
        return try {
            gson.fromJson(File(dir, "repatch.json").readText(), RepatchInfo::class.java)
                ?.takeIf { it.titleId == titleId }
        } catch (e: Exception) {
            null
        }
    }

    fun setRepatchEnabled(titleId: String, enabled: Boolean) {
        val dir = checkedContentDir("repatch", titleId)
        val file = File(dir, "repatch.json")
        requireNoSymlink(file)
        requireNoSymlink(File(dir, "repatch.json.tmp"))
        val info = repatchInfo(titleId) ?: throw IOException("rePatch not found")
        writeTextAtomic(file, gson.toJson(info.copy(disabled = !enabled)))
    }

    fun removeRepatch(titleId: String) {
        val dir = checkedContentDir("repatch", titleId)
        requireNoSymlinkTree(dir)
        if (dir.exists() && !dir.deleteRecursively()) throw IOException("cannot remove rePatch")
    }

    fun removeTitle(titleId: String) {
        requireValidTitleId(titleId)
        val dirs = listOf("library", "addons", "patch", "repatch")
            .map { checkedContentDir(it, titleId) }
        requireNoSymlink(File(filesDir, "titles"))
        for (dir in dirs) requireNoSymlinkTree(dir)
        var removed = true
        for (dir in dirs) {
            if (dir.exists() && !dir.deleteRecursively()) removed = false
        }
        val titleFile = File(filesDir, "titles/$titleId.json")
        if (titleFile.exists() && !titleFile.delete()) removed = false
        if (!removed) throw IOException("cannot remove title")
    }
}

private const val SAVE_FILE = "gamedata.zip"
private const val SAVE_FORMAT = 1
private const val MAX_SAVE_ENTRIES = 100_000
private const val MAX_SAVE_ENTRY_NAME = 4096
private const val MAX_SAVE_SIDECAR_BYTES = 16L * 1024 * 1024
private const val ZIP_LOCAL_SIGNATURE = 0x04034B50L
private const val ZIP_CENTRAL_SIGNATURE = 0x02014B50L
private const val ZIP_EOCD_SIGNATURE = 0x06054B50L
private const val ZIP64_SENTINEL = 0xFFFFFFFFL
private const val ZIP_ALLOWED_FLAGS = 0x080E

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

// Validate a picked container the way the runtime restores one: a raw zip
// structure both readers parse the same way, confined entry paths, no
// duplicates, and every guest file, directory, stat and slot on a persisted
// mount (savedata or ux0:). Anything else is
// refused whole, before the stored save is touched. Unknown entries are
// allowed so a newer container still imports, as the runtime allows.
private fun validateSaveContainer(file: File, titleId: String) {
    fun invalid(): Nothing = throw SaveImportException(wrongTitle = false)
    val sidecars = mutableMapOf<String, ByteArray>()
    val seenNames = mutableSetOf<String>()
    val seenKeys = mutableSetOf<String>()
    var recognised = 0
    val rawEntries = validateRawZipStructure(file)
    try {
        ZipFile(file).use { zip ->
            val entries = zip.entries()
            var count = 0
            while (entries.hasMoreElements()) {
                val entry = entries.nextElement()
                count++
                if (count > MAX_SAVE_ENTRIES) invalid()
                val rawEntry = rawEntries.getOrNull(count - 1) ?: invalid()
                val name = entry.name
                if (
                    name != rawEntry.name || entry.method != rawEntry.method ||
                    entry.crc != rawEntry.crc ||
                    entry.compressedSize != rawEntry.compressedSize ||
                    entry.size != rawEntry.uncompressedSize
                ) invalid()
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
            if (count != rawEntries.size) invalid()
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

// Raw zip entry: the central directory fields both readers must agree on.
private class RawZipEntry(
    val name: String,
    val method: Int,
    val crc: Long,
    val compressedSize: Long,
    val uncompressedSize: Long,
    val localOffset: Long,
    val dataEnd: Long
)

// Raw zip structure: absolute offsets from the first byte, a central
// directory ending where the end record starts, and no zip64, prefix,
// symlink, overlap or out-of-bounds entry. The runtime reads the same
// offsets and fields, so anything it would refuse is refused here first.
private fun validateRawZipStructure(file: File): List<RawZipEntry> {
    fun invalid(): Nothing = throw SaveImportException(wrongTitle = false)
    return try {
        RandomAccessFile(file, "r").use { zip ->
            fun readBytesAt(offset: Long, length: Int): ByteArray {
                val bytes = ByteArray(length)
                zip.seek(offset)
                zip.readFully(bytes)
                return bytes
            }

            val fileLength = zip.length()
            if (fileLength < 22) invalid()
            val tailLength = minOf(fileLength, 22L + 0xFFFFL).toInt()
            val tailOffset = fileLength - tailLength
            val tail = readBytesAt(tailOffset, tailLength)
            var eocdIndex = -1
            for (index in tailLength - 22 downTo 0) {
                if (zipU32(tail, index) == ZIP_EOCD_SIGNATURE) {
                    eocdIndex = index
                    break
                }
            }
            if (eocdIndex < 0) invalid()
            val eocdOffset = tailOffset + eocdIndex
            if (eocdOffset + 22 + zipU16(tail, eocdIndex + 20) != fileLength) invalid()
            val totalEntries = zipU16(tail, eocdIndex + 10)
            val centralSize = zipU32(tail, eocdIndex + 12)
            val centralOffset = zipU32(tail, eocdIndex + 16)
            if (
                zipU16(tail, eocdIndex + 4) != 0 ||
                zipU16(tail, eocdIndex + 6) != 0 ||
                zipU16(tail, eocdIndex + 8) != totalEntries ||
                totalEntries == 0xFFFF ||
                totalEntries > MAX_SAVE_ENTRIES ||
                centralSize == ZIP64_SENTINEL ||
                centralOffset == ZIP64_SENTINEL ||
                centralOffset + centralSize != eocdOffset
            ) invalid()

            val entries = mutableListOf<RawZipEntry>()
            val seenNames = mutableSetOf<String>()
            var cursor = centralOffset
            repeat(totalEntries) {
                if (cursor + 46 > eocdOffset) invalid()
                val central = readBytesAt(cursor, 46)
                if (zipU32(central, 0) != ZIP_CENTRAL_SIGNATURE) invalid()
                val versionNeeded = zipU16(central, 6)
                val flags = zipU16(central, 8)
                val method = zipU16(central, 10)
                val crc = zipU32(central, 16)
                val compressedSize = zipU32(central, 20)
                val uncompressedSize = zipU32(central, 24)
                val nameLength = zipU16(central, 28)
                val extraLength = zipU16(central, 30)
                val commentLength = zipU16(central, 32)
                val diskStart = zipU16(central, 34)
                val externalAttrs = zipU32(central, 38)
                val localOffset = zipU32(central, 42)
                if (
                    versionNeeded > 20 ||
                    (flags and ZIP_ALLOWED_FLAGS.inv()) != 0 ||
                    (method != ZipEntry.STORED && method != ZipEntry.DEFLATED) ||
                    diskStart != 0 ||
                    compressedSize == ZIP64_SENTINEL ||
                    uncompressedSize == ZIP64_SENTINEL ||
                    localOffset == ZIP64_SENTINEL ||
                    ((externalAttrs ushr 16) and 0xF000L) == 0xA000L ||
                    nameLength == 0 ||
                    (method == ZipEntry.STORED && compressedSize != uncompressedSize)
                ) invalid()
                val recordEnd = cursor + 46 + nameLength + extraLength + commentLength
                if (recordEnd > eocdOffset) invalid()
                val nameBytes = readBytesAt(cursor + 46, nameLength)
                val name = String(nameBytes, Charsets.UTF_8)
                if (!name.toByteArray(Charsets.UTF_8).contentEquals(nameBytes)) invalid()
                if (!seenNames.add(name)) invalid()
                if (name.endsWith("/") && (uncompressedSize != 0L || crc != 0L)) invalid()
                validateZipExtraFields(readBytesAt(cursor + 46 + nameLength, extraLength))

                if (localOffset + 30 > centralOffset) invalid()
                val local = readBytesAt(localOffset, 30)
                if (zipU32(local, 0) != ZIP_LOCAL_SIGNATURE) invalid()
                val localNameLength = zipU16(local, 26)
                val localExtraLength = zipU16(local, 28)
                val dataOffset = localOffset + 30 + localNameLength + localExtraLength
                val localCrc = zipU32(local, 14)
                val localCompressedSize = zipU32(local, 18)
                val localUncompressedSize = zipU32(local, 22)
                if (
                    zipU16(local, 4) > 20 ||
                    zipU16(local, 6) != flags ||
                    zipU16(local, 8) != method ||
                    localCompressedSize == ZIP64_SENTINEL ||
                    localUncompressedSize == ZIP64_SENTINEL ||
                    dataOffset > centralOffset ||
                    compressedSize > centralOffset - dataOffset
                ) invalid()
                if (!readBytesAt(localOffset + 30, localNameLength).contentEquals(nameBytes)) {
                    invalid()
                }
                validateZipExtraFields(
                    readBytesAt(localOffset + 30 + localNameLength, localExtraLength)
                )
                if ((flags and 0x0008) == 0) {
                    if (
                        localCrc != crc || localCompressedSize != compressedSize ||
                        localUncompressedSize != uncompressedSize
                    ) invalid()
                } else if (
                    (localCrc != 0L && localCrc != crc) ||
                    (localCompressedSize != 0L && localCompressedSize != compressedSize) ||
                    (localUncompressedSize != 0L && localUncompressedSize != uncompressedSize)
                ) invalid()
                entries.add(
                    RawZipEntry(
                        name = name,
                        method = method,
                        crc = crc,
                        compressedSize = compressedSize,
                        uncompressedSize = uncompressedSize,
                        localOffset = localOffset,
                        dataEnd = dataOffset + compressedSize
                    )
                )
                cursor = recordEnd
            }
            if (cursor != eocdOffset) invalid()
            if (entries.isNotEmpty()) {
                if (entries.minOf { it.localOffset } != 0L) invalid()
                val byOffset = entries.sortedBy { it.localOffset }
                for (index in 1 until byOffset.size) {
                    if (byOffset[index].localOffset < byOffset[index - 1].dataEnd) invalid()
                }
            }
            entries
        }
    } catch (e: SaveImportException) {
        throw e
    } catch (e: IOException) {
        invalid()
    }
}

// Extra fields: well-formed, and never the zip64 field.
private fun validateZipExtraFields(extra: ByteArray) {
    var at = 0
    while (at < extra.size) {
        if (extra.size - at < 4) throw SaveImportException(wrongTitle = false)
        val id = zipU16(extra, at)
        val size = zipU16(extra, at + 2)
        if (id == 0x0001 || size > extra.size - at - 4) {
            throw SaveImportException(wrongTitle = false)
        }
        at += 4 + size
    }
}

private fun zipU16(bytes: ByteArray, offset: Int): Int =
    (bytes[offset].toInt() and 0xFF) or ((bytes[offset + 1].toInt() and 0xFF) shl 8)

private fun zipU32(bytes: ByteArray, offset: Int): Long =
    (bytes[offset].toLong() and 0xFFL) or
        ((bytes[offset + 1].toLong() and 0xFFL) shl 8) or
        ((bytes[offset + 2].toLong() and 0xFFL) shl 16) or
        ((bytes[offset + 3].toLong() and 0xFFL) shl 24)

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
        val prefix = listOf("vitars game data, format ", "vitaslop game data, format ")
            .firstOrNull { trimmed.startsWith(it) }
        if (prefix != null) {
            sawFormat = true
            val format = trimmed.removePrefix(prefix).trim().toIntOrNull()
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
