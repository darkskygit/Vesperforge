class Vesperforge < Formula
  desc "Native long-context LLM and multimodal inference engine for Apple silicon"
  homepage "https://vesperforge.dev"
  url "https://github.com/darkskygit/Vesperforge/releases/download/v0.0.25/vesperforge-0.0.25-aarch64-apple-darwin.tar.gz"
  sha256 "44601ecef0f8a29b23417e8fea0d00ebc76f7c8a11494a101c226b0da9f406df"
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
