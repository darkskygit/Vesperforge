class Vesperforge < Formula
  desc "Native long-context LLM and multimodal inference engine for Apple silicon"
  homepage "https://vesperforge.dev"
  url "https://github.com/darkskygit/Vesperforge/releases/download/v0.0.2/vesperforge-0.0.2-aarch64-apple-darwin.tar.gz"
  sha256 "6a8da7892f3472eeadb2528990a985b2e5234f6f3ea33e39325f0fc855d72d73"
  license "AGPL-3.0-only"

  depends_on arch: :arm64
  depends_on macos: :tahoe

  def install
    if MacOS.full_version < "26.2"
      odie "Vesperforge requires macOS 26.2 or newer (found #{MacOS.full_version})."
    end
    # Binaries find the bundled MLX through @executable_path/../lib, so bin/
    # and lib/ stay together under libexec and only symlinks enter the prefix.
    libexec.install "bin", "lib"
    bin.install_symlink Dir["#{libexec}/bin/*"]
    doc.install "README.md", "THIRD_PARTY.md"
  end

  test do
    assert_match version.to_s, shell_output("#{bin}/vesperforge --version")
    assert_match "vesperforge", shell_output("#{bin}/vesperforge --help")
    assert_match "vesperforge-serve", shell_output("#{bin}/vesperforge-serve --help")
  end
end
