class Vesperforge < Formula
  desc "Native long-context LLM and multimodal inference engine for Apple silicon"
  homepage "https://vesperforge.dev"
  url "https://github.com/darkskygit/Vesperforge/releases/download/v0.0.11/vesperforge-0.0.11-aarch64-apple-darwin.tar.gz"
  sha256 "617a3a86f80e3ff22ab42fb3c7e9bb7b256ab7e04d320142d1f7d43f1100d5e7"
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
    bin.install_symlink Dir["#{libexec}/bin/*"]
    doc.install "README.md", "THIRD_PARTY.md"
  end

  test do
    assert_match version.to_s, shell_output("#{bin}/vesperforge --version")
    assert_match "vesperforge", shell_output("#{bin}/vesperforge --help")
    assert_match "vesperforge-serve", shell_output("#{bin}/vesperforge-serve --help")
  end
end
