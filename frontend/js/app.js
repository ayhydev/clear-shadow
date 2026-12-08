const form = document.querySelector("#upload-form");
const input = document.querySelector("#image");
const button = form.querySelector("button");
const statusText = document.querySelector("#status");
const results = document.querySelector("#results");
let originalUrl;

function clearResults() {
  results.hidden = true;
  for (const image of results.querySelectorAll("img"))
    image.removeAttribute("src");
  if (originalUrl) URL.revokeObjectURL(originalUrl);
  originalUrl = null;
}

input.addEventListener("change", () => {
  clearResults();
  statusText.textContent = input.files.length
    ? "Foto siap diproses."
    : "Pilih foto untuk mulai.";
});

form.addEventListener("submit", async (event) => {
  event.preventDefault();
  if (button.disabled || !input.files.length) return;
  const file = input.files[0];
  const body = new FormData(form);
  clearResults();
  input.disabled = button.disabled = true;
  statusText.textContent = "Sedang mendeteksi dan mengoreksi bayangan…";
  try {
    const response = await fetch("/api/process", { method: "POST", body });
    if (!response.ok) {
      if (response.status === 413)
        throw new Error("Unggahan terlalu besar. Pilih foto yang lebih kecil.");
      if (response.status === 400)
        throw new Error(
          "Periksa foto. Gunakan JPEG atau PNG yang dapat dibuka, maksimal 8 megapiksel.",
        );
      throw new Error("Server gagal memproses foto. Coba lagi.");
    }
    const data = await response.json();
    originalUrl = URL.createObjectURL(file);
    document.querySelector("#original").src = originalUrl;
    document.querySelector("#mask").src = data.mask;
    document.querySelector("#result").src = data.result;
    results.hidden = false;
    const messages = {
      corrected: "Koreksi selesai.",
      no_shadow: "Tidak ada bayangan terdeteksi. Hasil sama dengan foto asli.",
      no_reference:
        "Seluruh foto terdeteksi sebagai bayangan. Koreksi memerlukan area tanpa bayangan.",
    };
    statusText.textContent = messages[data.status];
  } catch (error) {
    statusText.textContent =
      error instanceof TypeError
        ? "Server tidak dapat dijangkau. Periksa koneksi lalu coba lagi."
        : error.message;
  } finally {
    input.disabled = button.disabled = false;
  }
});
