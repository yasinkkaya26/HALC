
#include <Wire.h>
#include <Adafruit_GFX.h>
#include <Adafruit_SSD1306.h>

#define SCREEN_WIDTH 128
#define SCREEN_HEIGHT 64
#define OLED_RESET -1

Adafruit_SSD1306 display(
    SCREEN_WIDTH,
    SCREEN_HEIGHT,
    &Wire,
    OLED_RESET
);

bool displayReady = false;
unsigned long previousMillis = 0;

void setup() {
    Serial.begin(115200);
    Wire.begin();

    uint8_t address = 0;

    for (uint8_t i = 0x3C; i <= 0x3D; i++) {
        Wire.beginTransmission(i);

        if (Wire.endTransmission() == 0) {
            address = i;
            break;
        }
    }

    if (address == 0) {
        Serial.println(F("OLED not detected"));
        return;
    }

    Serial.print(F("OLED address: 0x"));
    Serial.println(address, HEX);

    displayReady = display.begin(
        SSD1306_SWITCHCAPVCC,
        address
    );

    if (!displayReady) {
        Serial.println(F("OLED initialization failed"));
        return;
    }

    Serial.println(F("OLED Ready"));
}

void loop() {
    if (!displayReady) return;

    unsigned long now = millis();

    if (now - previousMillis >= 1000) {
        previousMillis = now;

        display.clearDisplay();
        display.setTextColor(SSD1306_WHITE);

        display.setTextSize(2);
        display.setCursor(0, 0);
        display.println(F("HALC"));

        display.setTextSize(1);
        display.println(F("---------------------"));
        display.println(F("Hardware: Arduino"));
        display.println(F("Strategy: Margin"));
        display.println(F("Status: READY"));

        display.print(F("Uptime: "));
        display.print(now / 1000);
        display.println(F("s"));

        display.display();
    }
}
