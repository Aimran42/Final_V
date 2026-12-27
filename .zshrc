# Disable interactive startup greeting / default mail check
unset MAILCHECK

# ==============================================================================
# VS CODE CONFIGURATION
# ==============================================================================

# Add VS Code to PATH (macOS default path)
export PATH="$PATH:/Applications/Visual Studio Code.app/Contents/Resources/app/bin"

# Visual Studio Code Aliases
alias code="flatpak run com.visualstudio.code \$(pwd)"
alias c="code ."

# ==============================================================================
# GIT ALIASES & SHORTCUTS
# ==============================================================================

# Core Git Commands
alias g="git"
alias gs="git status"
alias gcl="git clone"
alias gc="git commit -m"
alias gca="git commit --amend"
alias gp="git push"
alias gpf="git push --force-with-lease"
alias gl="git pull"
alias gsw="git switch"
alias gcb="git switch -c"
alias gb="git branch"
alias gba="git branch -a"
alias gbd="git branch -d"
alias gd="git diff"
alias glog="git log --oneline --graph --decorate"

# Staging & Unstaging
alias ga="git add"
alias gaa="git add ."
alias grs="git restore --staged"

# GitHub CLI (gh) Commands
alias ghpr="gh pr create"
alias ghpv="gh pr view --web"
alias ghvw="gh repo view --web"
alias ghco="gh pr checkout"

# ==============================================================================
# NAVIGATION & UTILITIES
# ==============================================================================

alias ..="cd .."
alias ...="cd ../.."
alias ....="cd ../../.."
alias ls="ls -la"
alias cls="clear"

# Create directory and jump into it
mkcd() {
    mkdir -p "$1" && cd "$1"
}

# ==============================================================================
# PROMPT CONFIGURATION
# ==============================================================================

autoload -U colors && colors

# Helper function to display active git branch
parse_git_branch() {
    git branch 2>/dev/null | sed -e '/^[^*]/d' -e 's/* \(.*\)/ (\1)/'
}

# Prompt: username@directory (git-branch) %
PROMPT='%F{cyan}%n%f@%F{green}%1~%f%F{yellow}$(parse_git_branch)%f %# '

export UV_CACHE_DIR="/goinfre/$USER/.cache/uv"
export UV_PROJECT_ENVIRONMENT="/goinfre/$USER/Call_me_1337_42/.venv"
export HF_HOME="/goinfre/$USER/.cache/huggingface"

echo "Environment variables set:"
echo "UV_CACHE_DIR=$UV_CACHE_DIR"
echo "UV_PROJECT_ENVIRONMENT=$UV_PROJECT_ENVIRONMENT"
echo "HF_HOME=$HF_HOME"%                        
