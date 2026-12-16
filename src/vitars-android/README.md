# vitars-android

Android JNI host for Vitars, built as `libvitars_android.so` for the Kotlin
app in `../../android/`.

- Kotlin owns the UI and lifecycle. This crate owns the JNI boundary,
  guest worker, graphics presentation, audio output, import bridge, and
  logging.
- Dynarmic is the only CPU engine. There is no fallback engine or feature
  switch that selects another one.
- Guest execution runs on a dedicated worker thread. Input crosses from
  Android threads through shared atomic state; the guest does not call
  back into Java.
- Keep Android-specific behaviour here. Shared emulation belongs in
  `vitars-core`, shared host mechanisms in `vitars-native`, and GPU work
  in `vitars-gpu`.
