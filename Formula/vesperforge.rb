class Vesperforge < Formula
  desc "Native long-context LLM and multimodal inference engine for Apple silicon"
  homepage "https://vesperforge.dev"
  url "https://github.com/darkskygit/Vesperforge/releases/download/v0.0.49/vesperforge-0.0.49-aarch64-apple-darwin.tar.gz"
  sha256 "f813147077148ae4b78175c5bf8504f5b7509690bb68ca908370d9c8638cf11f"
  license "AGPL-3.0-only"

  depends_on arch: :arm64
  depends_on macos: :tahoe

  def install
    if MacOS.full_version < "26.2"
      odie "Vesperforge requires macOS 26.2 or newer (found #{MacOS.full_version})."
    end
    # Binaries find the bundled MLX library and runtime Metal headers through
    # @executable_path/../lib, so bin/, lib/ and include/ stay together under
    # libexec and only symlinks enter the prefix.
    libexec.install "bin", "lib", "include"
    %w[
      vesperforge
      vesperforge-serve
      vesperforge-image
      vesperforge-upscale
      vesperforge-bench
    ].each { |b| bin.install_symlink libexec/"bin"/b }
    doc.install "README.md", "THIRD_PARTY.md"
  end

  def post_install
    (var/"vesperforge").mkpath
    (var/"log").mkpath
  end

  def caveats
    <<~EOS
      The server reads ~/.vesperforge/vesperforge.toml and creates it on first start.
      Put checkpoints in ~/.vesperforge/models and add a [models.<id>] table for each.
      Run `brew services start vesperforge` to start the server at login.
    EOS
  end

  service do
    run [opt_bin/"vesperforge-serve"]
    keep_alive crashed: true
    working_dir var/"vesperforge"
    log_path var/"log/vesperforge.log"
    error_log_path var/"log/vesperforge.log"
    environment_variables PATH: std_service_path_env
  end

  test do
    assert_match version.to_s, shell_output("#{bin}/vesperforge --version")
    assert_match version.to_s, shell_output("#{bin}/vesperforge-serve --version")
    assert_match version.to_s, shell_output("#{bin}/vesperforge-image --version")
    assert_match version.to_s, shell_output("#{bin}/vesperforge-upscale --version")
    assert_match version.to_s, shell_output("#{bin}/vesperforge-bench --version")
    assert_match "vesperforge", shell_output("#{bin}/vesperforge --help")
    assert_match "vesperforge-serve", shell_output("#{bin}/vesperforge-serve --help")
    assert_match "vesperforge-image", shell_output("#{bin}/vesperforge-image --help")
    refute_path_exists bin/"vesperforge-lossy-gate"
  end
end
