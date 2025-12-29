/**
 * Search for Fashion - Frontend Application
 * Handles chat interactions, image uploads, and result display
 */

// API Configuration
const API_BASE = "/api";

// DOM Elements
const chatContainer = document.getElementById("chatContainer");
const chatForm = document.getElementById("chatForm");
const messageInput = document.getElementById("messageInput");
const imageInput = document.getElementById("imageInput");
const imagePreviewContainer = document.getElementById("imagePreviewContainer");
const imagePreview = document.getElementById("imagePreview");
const sendBtn = document.getElementById("sendBtn");
const loadingOverlay = document.getElementById("loadingOverlay");
const debugPanel = document.getElementById("debugPanel");
const debugContent = document.getElementById("debugContent");
const debugQueries = document.getElementById("debugQueries");
const debugWeights = document.getElementById("debugWeights");

// State
let selectedImage = null;
let chatHistory = [];
let welcomeVisible = true;

// Initialize
document.addEventListener("DOMContentLoaded", () => {
  chatForm.addEventListener("submit", handleSubmit);
  messageInput.addEventListener("keydown", (e) => {
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      handleSubmit(e);
    }
  });
});

/**
 * Handle form submission (chat message)
 */
async function handleSubmit(e) {
  e.preventDefault();

  const message = messageInput.value.trim();

  if (!message && !selectedImage) {
    return;
  }

  // Clear welcome message on first query
  if (welcomeVisible) {
    const welcomeEl = chatContainer.querySelector(".welcome-message");
    if (welcomeEl) {
      welcomeEl.remove();
    }
    welcomeVisible = false;
  }

  // Show user message
  addUserMessage(message, selectedImage);

  // Clear inputs
  messageInput.value = "";
  const imageForRequest = selectedImage;
  removeImage();

  // Show loading
  setLoading(true);

  try {
    // Build form data
    const formData = new FormData();
    formData.append("message", message);
    formData.append("include_debug", "true");

    if (imageForRequest) {
      formData.append("image", imageForRequest);
    }

    if (chatHistory.length > 0) {
      formData.append("chat_history", JSON.stringify(chatHistory));
    }

    // Send request
    const response = await fetch(`${API_BASE}/chat`, {
      method: "POST",
      body: formData,
    });

    if (!response.ok) {
      throw new Error(`HTTP ${response.status}: ${response.statusText}`);
    }

    const data = await response.json();

    // Update chat history
    chatHistory.push({ role: "user", content: message });
    chatHistory.push({ role: "assistant", content: data.assistant_message });

    // Display response
    addAssistantMessage(data.assistant_message, data.results);

    // Update debug info
    if (data.debug) {
      updateDebugPanel(data.debug);
    }
  } catch (error) {
    console.error("Chat error:", error);
    addErrorMessage(`Failed to get response: ${error.message}`);
  } finally {
    setLoading(false);
  }
}

/**
 * Add user message to chat
 */
function addUserMessage(text, image) {
  const messageEl = document.createElement("div");
  messageEl.className = "chat-message user-message";

  let queryContent = "";
  if (text) {
    queryContent += `<span class="query-text">${escapeHtml(text)}</span>`;
  }
  if (image) {
    const imageUrl = URL.createObjectURL(image);
    queryContent += `<img src="${imageUrl}" class="query-image" alt="Uploaded image">`;
  }

  messageEl.innerHTML = `
        <div class="message-header">
            <div class="message-avatar user">👤</div>
            <span class="message-role">You</span>
        </div>
        <div class="message-content">
            <div class="user-query">
                ${queryContent}
            </div>
        </div>
    `;

  chatContainer.appendChild(messageEl);
  scrollToBottom();
}

/**
 * Add assistant message with results to chat
 */
function addAssistantMessage(text, results) {
  const messageEl = document.createElement("div");
  messageEl.className = "chat-message assistant-message";

  let resultsHtml = "";
  if (results && results.length > 0) {
    resultsHtml = `
            <div class="results-grid">
                ${results.map((product) => createProductCard(product)).join("")}
            </div>
        `;
  }

  messageEl.innerHTML = `
        <div class="message-header">
            <div class="message-avatar assistant">✨</div>
            <span class="message-role">Fashion Assistant</span>
        </div>
        <div class="message-content">
            <p class="assistant-answer">${escapeHtml(text)}</p>
            ${resultsHtml}
        </div>
    `;

  chatContainer.appendChild(messageEl);
  scrollToBottom();
}

/**
 * Create a product card HTML
 */
function createProductCard(product) {
  const score = (product.score * 100).toFixed(0);
  const imageUrl =
    product.image_url ||
    'data:image/svg+xml,<svg xmlns="http://www.w3.org/2000/svg" width="100" height="100"><rect fill="%23252542" width="100" height="100"/><text x="50%" y="50%" dominant-baseline="middle" text-anchor="middle" fill="%2364748b" font-size="12">No Image</text></svg>';

  return `
        <div class="product-card">
            <img 
                src="${escapeHtml(imageUrl)}" 
                class="product-image" 
                alt="${escapeHtml(product.description)}"
                onerror="this.src='data:image/svg+xml,<svg xmlns=%22http://www.w3.org/2000/svg%22 width=%22100%22 height=%22100%22><rect fill=%22%23252542%22 width=%22100%22 height=%22100%22/></svg>'"
            >
            <div class="product-info">
                <p class="product-description">${escapeHtml(
                  product.description
                )}</p>
                <div class="product-meta">
                    <span>${escapeHtml(product.category || "Fashion")}</span>
                    <span class="product-score">${score}%</span>
                </div>
            </div>
        </div>
    `;
}

/**
 * Add error message to chat
 */
function addErrorMessage(text) {
  const messageEl = document.createElement("div");
  messageEl.className = "chat-message error-message";
  messageEl.innerHTML = `
        <div class="message-header">
            <div class="message-avatar" style="background: #ef4444;">⚠️</div>
            <span class="message-role">Error</span>
        </div>
        <div class="message-content">
            <p class="assistant-answer" style="color: #f87171;">${escapeHtml(
              text
            )}</p>
        </div>
    `;

  chatContainer.appendChild(messageEl);
  scrollToBottom();
}

/**
 * Handle image selection
 */
function handleImageSelect(e) {
  const file = e.target.files[0];
  if (file) {
    selectedImage = file;
    imagePreview.src = URL.createObjectURL(file);
    imagePreviewContainer.style.display = "block";
  }
}

/**
 * Remove selected image
 */
function removeImage() {
  selectedImage = null;
  imageInput.value = "";
  imagePreviewContainer.style.display = "none";
  imagePreview.src = "";
}

/**
 * Set loading state
 */
function setLoading(loading) {
  if (loading) {
    loadingOverlay.classList.add("active");
    sendBtn.disabled = true;
  } else {
    loadingOverlay.classList.remove("active");
    sendBtn.disabled = false;
  }
}

/**
 * Set query from example button
 */
function setQuery(query) {
  messageInput.value = query;
  messageInput.focus();
}

/**
 * Toggle debug panel
 */
function toggleDebug() {
  debugContent.classList.toggle("open");
}

/**
 * Update debug panel with search info
 */
function updateDebugPanel(debug) {
  // Update queries
  debugQueries.innerHTML = debug.intermediate_queries
    .map((q) => `<li>${escapeHtml(q)}</li>`)
    .join("");

  // Update weights
  const textWeight = (debug.weights.text || 0) * 100;
  const imageWeight = (debug.weights.image || 0) * 100;

  debugWeights.innerHTML = `
        <div class="weight-bar">
            <div class="weight-label">Text: ${textWeight.toFixed(0)}%</div>
            <div class="weight-progress">
                <div class="weight-fill" style="width: ${textWeight}%"></div>
            </div>
        </div>
        <div class="weight-bar">
            <div class="weight-label">Image: ${imageWeight.toFixed(0)}%</div>
            <div class="weight-progress">
                <div class="weight-fill" style="width: ${imageWeight}%"></div>
            </div>
        </div>
    `;

  // Show debug panel
  debugPanel.style.display = "block";
}

/**
 * Scroll chat to bottom
 */
function scrollToBottom() {
  chatContainer.scrollTop = chatContainer.scrollHeight;
}

/**
 * Escape HTML to prevent XSS
 */
function escapeHtml(text) {
  if (!text) return "";
  const div = document.createElement("div");
  div.textContent = text;
  return div.innerHTML;
}
