class VesperforgeHarness < Formula
  desc "Local agent harness and web UI for Vesperforge"
  homepage "https://vesperforge.dev"
  url "https://github.com/darkskygit/Vesperforge/releases/download/v0.0.54/vesperforge-harness-0.0.54-aarch64-apple-darwin.tar.gz"
  sha256 "84bd595058a6898b18a004804d4e2cee0ad7b0bf5a59086d6f40251a4481f82b"
  license "AGPL-3.0-only"

  depends_on arch: :arm64
  depends_on macos: :tahoe

  def install
    if MacOS.full_version < "26.2"
      odie "Vesperforge requires macOS 26.2 or newer (found #{MacOS.full_version})."
    end
    bin.install "bin/vesperforge-harness"
    doc.install "LICENSE", "THIRD_PARTY.md"
  end

  def post_install
    (var/"vesperforge-harness").mkpath
    (var/"log").mkpath
  end

  def caveats
    <<~EOS
      The web UI listens on http://127.0.0.1:7878 and connects to vesperforge-serve.
      State lives under ~/.vesperforge/state/harness and default sessions open in ~/.vesperforge/workspace.
      Run `brew services start vesperforge-harness` to start the service at login.
    EOS
  end

  service do
    run [opt_bin/"vesperforge-harness", "serve", "--service"]
    keep_alive crashed: true
    working_dir var/"vesperforge-harness"
    log_path var/"log/vesperforge-harness.log"
    error_log_path var/"log/vesperforge-harness.log"
    environment_variables PATH: std_service_path_env
  end

  test do
    assert_match version.to_s, shell_output("#{bin}/vesperforge-harness --version")
    assert_match "vesperforge-harness", shell_output("#{bin}/vesperforge-harness --help")
  end
end
