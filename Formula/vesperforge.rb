class Vesperforge < Formula
  desc "Native long-context LLM and multimodal inference engine for Apple silicon"
  homepage "https://vesperforge.dev"
  url "https://github.com/darkskygit/Vesperforge/releases/download/v0.0.85/vesperforge-0.0.85-aarch64-apple-darwin.tar.gz"
  sha256 "bd77583cf5b9462c57adb19a06383cb51d46838b837a19702dda98bd8008ce3b"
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
    %w[vesperforge vesperforge-harness].each { |b| bin.install_symlink libexec/"bin"/b }
    doc.install "LICENSE", "README.md", "THIRD_PARTY.md"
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
      Run `vesperforge-harness serve` and open http://127.0.0.1:7878
      to use the bundled Web client with the local server.
    EOS
  end

  service do
    run [opt_bin/"vesperforge", "serve"]
    keep_alive crashed: true
    working_dir var/"vesperforge"
    log_path var/"log/vesperforge.log"
    error_log_path var/"log/vesperforge.log"
    environment_variables PATH: std_service_path_env
  end

  test do
    %w[vesperforge vesperforge-harness].each do |binary|
      assert_match version.to_s, shell_output("#{bin}/#{binary} --version")
      assert_match binary, shell_output("#{bin}/#{binary} --help")
    end

    %w[serve image upscale].each do |subcommand|
      assert_match version.to_s, shell_output("#{bin}/vesperforge #{subcommand} --version")
      assert_match "vesperforge #{subcommand}", shell_output("#{bin}/vesperforge #{subcommand} --help")
    end

    expected_bins = %w[vesperforge vesperforge-harness]
    [bin, libexec/"bin"].each do |dir|
      assert_equal expected_bins, dir.children.map { |p| p.basename.to_s }.sort
      dir.children.each { |p| assert_predicate p, :executable? }
    end
  end
end
