package dev._54k.farlight.server;

import dev._54k.farlight.FarlightConfig;
import dev._54k.farlight.FarlightMod;

import java.io.BufferedReader;
import java.io.IOException;
import java.io.InputStream;
import java.io.InputStreamReader;
import java.net.InetSocketAddress;
import java.net.Socket;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.StandardCopyOption;
import java.nio.file.attribute.PosixFilePermission;
import java.security.MessageDigest;
import java.security.NoSuchAlgorithmException;
import java.util.EnumSet;
import java.util.HexFormat;
import java.util.Locale;
import java.util.Set;
import java.util.concurrent.TimeUnit;

/**
 * Extracts and manages the lifecycle of the bundled {@code farlight-worker} Rust binary
 * packaged inside the mod JAR at {@code /META-INF/farlight-native/<os>-<arch>/farlight-worker}.
 *
 * <p>Automatically spawns the worker on server start, pipes its logs to SLF4J, waits briefly
 * for the Plane A socket to become ready, and terminates it cleanly on server stop or JVM exit.</p>
 */
public final class EmbeddedWorkerManager {
    private static final String NATIVE_RESOURCE_ROOT = "/META-INF/farlight-native/";

    private volatile Process workerProcess;
    private volatile Thread shutdownHook;

    /**
     * Extracts and starts the embedded Rust worker if bundled for the current platform.
     *
     * @param serverRootDir server working directory (used for extracting binary &amp; runtime config)
     * @return {@code true} if the embedded worker is running and ready, {@code false} otherwise
     */
    public synchronized boolean start(Path serverRootDir) {
        stop();

        String platform = detectPlatform();
        boolean isWindows = platform.startsWith("windows-");
        String binName = isWindows ? "farlight-worker.exe" : "farlight-worker";
        String resourcePath = NATIVE_RESOURCE_ROOT + platform + "/" + binName;

        try (InputStream in = EmbeddedWorkerManager.class.getResourceAsStream(resourcePath)) {
            if (in == null) {
                FarlightMod.LOGGER.info(
                        "No bundled farlight-worker found in JAR for platform {} (resource {}); expecting external worker if configured",
                        platform, resourcePath
                );
                return false;
            }

            Path workDir = serverRootDir.resolve("farlight-runtime").toAbsolutePath();
            Files.createDirectories(workDir);
            Path binPath = workDir.resolve(binName);
            extractIfChanged(in, binPath, isWindows);

            Path configPath = workDir.resolve("farlight-worker.toml");
            writeWorkerConfig(configPath, workDir);

            // Clean up any stale Unix domain socket left by a previous crash
            if (!isWindows && FarlightConfig.SERVER.backendTransport.get() == FarlightConfig.BackendTransport.UDS) {
                Path uds = Path.of(FarlightConfig.SERVER.backendUdsPath.get());
                try {
                    Files.deleteIfExists(uds);
                } catch (IOException ignored) {
                }
            }

            ProcessBuilder pb = new ProcessBuilder(
                    binPath.toString(),
                    "--config",
                    configPath.toString()
            );
            pb.directory(workDir.toFile());
            pb.redirectErrorStream(true);

            Process proc = pb.start();
            this.workerProcess = proc;
            startLogPump(proc);
            registerShutdownHook(proc);

            boolean ready = waitUntilReady(proc, 3000L);
            if (ready) {
                FarlightMod.LOGGER.info("Embedded farlight-worker started (pid={}, platform={})", proc.pid(), platform);
            } else if (!proc.isAlive()) {
                FarlightMod.LOGGER.warn("Embedded farlight-worker exited prematurely (exitCode={})", proc.exitValue());
                this.workerProcess = null;
                return false;
            } else {
                FarlightMod.LOGGER.info("Embedded farlight-worker launched (pid={}); PlaneAClient will finish connecting", proc.pid());
            }
            return true;
        } catch (Exception e) {
            FarlightMod.LOGGER.warn("Failed to start embedded farlight-worker: {}", e.getMessage());
            stop();
            return false;
        }
    }

    /**
     * Gracefully terminates the embedded Rust worker subprocess if running.
     */
    public synchronized void stop() {
        Thread hook = this.shutdownHook;
        this.shutdownHook = null;
        if (hook != null) {
            try {
                Runtime.getRuntime().removeShutdownHook(hook);
            } catch (IllegalStateException ignored) {
                // JVM is already shutting down
            }
        }

        Process proc = this.workerProcess;
        this.workerProcess = null;
        if (proc != null) {
            terminateProcess(proc);
        }
    }

    public boolean isRunning() {
        Process proc = this.workerProcess;
        return proc != null && proc.isAlive();
    }

    private static void terminateProcess(Process proc) {
        if (!proc.isAlive()) {
            return;
        }
        long pid = proc.pid();
        proc.destroy();
        try {
            if (!proc.waitFor(3, TimeUnit.SECONDS)) {
                FarlightMod.LOGGER.warn("Embedded farlight-worker (pid={}) did not exit in 3s; forcing termination", pid);
                proc.destroyForcibly();
                proc.waitFor(2, TimeUnit.SECONDS);
            }
            FarlightMod.LOGGER.info("Stopped embedded farlight-worker (pid={})", pid);
        } catch (InterruptedException e) {
            Thread.currentThread().interrupt();
            proc.destroyForcibly();
        }
    }

    private void registerShutdownHook(Process proc) {
        Thread hook = new Thread(() -> terminateProcess(proc), "farlight-worker-shutdown");
        this.shutdownHook = hook;
        try {
            Runtime.getRuntime().addShutdownHook(hook);
        } catch (IllegalStateException ignored) {
        }
    }

    private static void startLogPump(Process proc) {
        Thread pump = new Thread(() -> {
            try (BufferedReader reader = new BufferedReader(
                    new InputStreamReader(proc.getInputStream(), StandardCharsets.UTF_8))) {
                String line;
                while ((line = reader.readLine()) != null) {
                    FarlightMod.LOGGER.info("[farlight-worker] {}", line);
                }
            } catch (IOException ignored) {
            }
        }, "farlight-worker-log");
        pump.setDaemon(true);
        pump.start();
    }

    private static boolean waitUntilReady(Process proc, long timeoutMs) {
        long deadline = System.nanoTime() + TimeUnit.MILLISECONDS.toNanos(timeoutMs);
        FarlightConfig.BackendTransport transport = FarlightConfig.SERVER.backendTransport.get();
        Path udsPath = Path.of(FarlightConfig.SERVER.backendUdsPath.get());
        String host = FarlightConfig.SERVER.backendHost.get();
        int port = FarlightConfig.SERVER.backendPort.get();

        while (System.nanoTime() < deadline) {
            if (!proc.isAlive()) {
                return false;
            }
            if (transport == FarlightConfig.BackendTransport.UDS) {
                if (Files.exists(udsPath)) {
                    return true;
                }
            } else {
                try (Socket s = new Socket()) {
                    s.connect(new InetSocketAddress(host, port), 150);
                    return true;
                } catch (IOException ignored) {
                }
            }
            try {
                Thread.sleep(50L);
            } catch (InterruptedException e) {
                Thread.currentThread().interrupt();
                return false;
            }
        }
        return false;
    }

    private static void writeWorkerConfig(Path configPath, Path workDir) throws IOException {
        String udsPath = FarlightConfig.SERVER.backendUdsPath.get().replace("\\", "\\\\");
        String host = FarlightConfig.SERVER.backendHost.get();
        int port = FarlightConfig.SERVER.backendPort.get();
        String dbPath = workDir.resolve("farlight-lod.redb").toString().replace("\\", "\\\\");

        String toml = """
                # Auto-generated by Farlight EmbeddedWorkerManager
                [runtime]
                io_worker_threads = 0
                compute_threads = 0

                [plane_a]
                unix_socket = "%s"
                tcp_bind = "%s:%d"
                max_frame_bytes = 16777216

                [plane_b]
                enabled = false
                quic_bind = "127.0.0.1:25581"

                [storage]
                db_path = "%s"
                zstd_level = 3

                [metrics]
                enabled = false
                http_bind = "127.0.0.1:9100"

                [auth]
                clock_skew_secs = 30
                """.formatted(udsPath, host, port, dbPath);

        Files.writeString(configPath, toml, StandardCharsets.UTF_8);
    }

    private static void extractIfChanged(InputStream in, Path target, boolean isWindows) throws IOException {
        byte[] bytes = in.readAllBytes();
        String desiredHash = sha256Hex(bytes);

        if (Files.exists(target)) {
            try {
                String existingHash = sha256Hex(Files.readAllBytes(target));
                if (desiredHash.equals(existingHash)) {
                    ensureExecutable(target, isWindows);
                    return;
                }
            } catch (IOException ignored) {
            }
        }

        Path tmp = target.resolveSibling(target.getFileName() + ".tmp");
        Files.write(tmp, bytes);
        ensureExecutable(tmp, isWindows);
        Files.move(tmp, target, StandardCopyOption.REPLACE_EXISTING);
    }

    private static void ensureExecutable(Path path, boolean isWindows) throws IOException {
        if (isWindows) {
            return;
        }
        try {
            Set<PosixFilePermission> perms = EnumSet.of(
                    PosixFilePermission.OWNER_READ,
                    PosixFilePermission.OWNER_WRITE,
                    PosixFilePermission.OWNER_EXECUTE,
                    PosixFilePermission.GROUP_READ,
                    PosixFilePermission.GROUP_EXECUTE
            );
            Files.setPosixFilePermissions(path, perms);
        } catch (UnsupportedOperationException ignored) {
            path.toFile().setExecutable(true, false);
        }
    }

    private static String sha256Hex(byte[] data) {
        try {
            MessageDigest md = MessageDigest.getInstance("SHA-256");
            return HexFormat.of().formatHex(md.digest(data));
        } catch (NoSuchAlgorithmException e) {
            throw new IllegalStateException(e);
        }
    }

    static String detectPlatform() {
        String os = System.getProperty("os.name", "").toLowerCase(Locale.ROOT);
        String arch = System.getProperty("os.arch", "").toLowerCase(Locale.ROOT);

        String normOs;
        if (os.contains("linux")) {
            normOs = "linux";
        } else if (os.contains("win")) {
            normOs = "windows";
        } else if (os.contains("mac") || os.contains("darwin")) {
            normOs = "macos";
        } else {
            normOs = os.replaceAll("[^a-z0-9]", "");
        }

        String normArch;
        if (arch.equals("amd64") || arch.equals("x86_64")) {
            normArch = "x86_64";
        } else if (arch.equals("aarch64") || arch.equals("arm64")) {
            normArch = "aarch64";
        } else {
            normArch = arch.replaceAll("[^a-z0-9_]", "");
        }

        return normOs + "-" + normArch;
    }
}
