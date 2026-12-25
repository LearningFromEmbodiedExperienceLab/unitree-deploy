#!/usr/bin/env bash
# Orin 板载环境配置: zsh/git/vim + Oh My Zsh + uv(清华源)
# 用法: bash .cfg/setup_orin.sh   # 完成后 exec zsh 或重新登录
set -euo pipefail

UV_INDEX="https://mirrors.tuna.tsinghua.edu.cn/pypi/web/simple"

# 1. 安装 zsh git vim（curl 为 Oh My Zsh / uv 安装脚本所需）
sudo apt-get update
sudo DEBIAN_FRONTEND=noninteractive apt-get install -y zsh git vim curl

# 2. zsh 设为默认 shell
ZSH_BIN="$(command -v zsh)"
[ "$(getent passwd "$USER" | cut -d: -f7)" != "$ZSH_BIN" ] && sudo chsh -s "$ZSH_BIN" "$USER"

# 3. Oh My Zsh（非交互，已装跳过）
if [ ! -d "$HOME/.oh-my-zsh" ]; then
  RUNZSH=no CHSH=no KEEP_ZSHRC=yes \
    sh -c "$(curl -fsSL https://raw.githubusercontent.com/ohmyzsh/ohmyzsh/master/tools/install.sh)" "" --unattended
fi

# 4. uv（已装跳过）
export PATH="$HOME/.local/bin:$PATH"
command -v uv >/dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh
grep -q '.local/bin' "$HOME/.zshrc" 2>/dev/null || \
  echo 'export PATH="$HOME/.local/bin:$PATH"' >> "$HOME/.zshrc"

# 5. uv 清华源
mkdir -p "$HOME/.config/uv"
grep -q 'mirrors.tuna.tsinghua.edu.cn' "$HOME/.config/uv/uv.toml" 2>/dev/null || cat > "$HOME/.config/uv/uv.toml" <<EOF
[[index]]
url = "$UV_INDEX"
default = true
EOF

echo "完成: shell=$(getent passwd "$USER" | cut -d: -f7), $(uv --version)，重新登录或 exec zsh 生效"
