const { Client, LocalAuth } = require("whatsapp-web.js");
const qrcode = require("qrcode-terminal");
const axios = require("axios");

const client = new Client({
    authStrategy: new LocalAuth(),
});

client.on("qr", (qr) => {
    qrcode.generate(qr, { small: true });
    console.log("Scan QR di atas dengan WhatsApp di HP kamu.");
});

client.on("ready", () => {
    console.log("Bot WhatsApp Starbud siap!");
});

client.on("message", async (msg) => {
    if (msg.fromMe || !msg.body || msg.from.endsWith("@g.us")) return;
    try {
        const res = await axios.post("http://localhost:8000/api/v1/chat", {
            pertanyaan: msg.body.slice(0, 300),
        });
        const balasan = res.data.jawaban || res.data.answer;
        if (balasan) await msg.reply(balasan);
    } catch (err) {
        console.error("Error API:", err.message);
    }
});

client.initialize();