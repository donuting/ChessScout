#!/usr/bin/env bash
# One-time setup of a fresh Oracle Cloud Ubuntu VM for the ChessScout demo.
#
#   curl -fsSL https://raw.githubusercontent.com/donuting/ChessScout/main/deploy/oracle-setup.sh | bash
#
# It installs Docker, opens ports 80 and 443 in the VM's own firewall, clones the repository to
# ~/chessscout and starts the demo. Ports 80 and 443 must also be opened in Oracle's console
# (the subnet's security list); see the README.
set -euo pipefail

repository="${REPOSITORY:-https://github.com/donuting/ChessScout.git}"
folder="$HOME/chessscout"

echo "== Installing Docker"
sudo apt-get update -q
sudo apt-get install -y -q git ca-certificates curl
if ! command -v docker >/dev/null; then
    curl -fsSL https://get.docker.com | sudo sh
fi
sudo usermod -aG docker "$USER"

echo "== Opening ports 80 and 443"
# Oracle's Ubuntu images reject everything but SSH in iptables, ahead of any later rule, so
# these go in at the top, and are saved so they survive a reboot.
for port in 80 443; do
    if ! sudo iptables -C INPUT -p tcp --dport "$port" -j ACCEPT 2>/dev/null; then
        sudo iptables -I INPUT 1 -p tcp --dport "$port" -j ACCEPT
    fi
done
if command -v netfilter-persistent >/dev/null; then
    sudo netfilter-persistent save
fi

echo "== Getting the code"
if [ -d "$folder/.git" ]; then
    git -C "$folder" pull --quiet
else
    git clone --quiet "$repository" "$folder"
fi
chmod +x "$folder/deploy/update.sh"

echo "== Building and starting (the first build takes several minutes)"
# The docker group only applies to new logins, so sg gives this shell it for the first run.
sg docker -c "$folder/deploy/update.sh"

echo
echo "Done. Open http://<this VM's public IP> (shown on the instance's page in Oracle's console)."
echo "Log out and back in before running docker yourself."
