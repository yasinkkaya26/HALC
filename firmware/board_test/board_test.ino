
const unsigned long INTERVAL = 1000;

unsigned long previousMillis = 0;
bool ledState = false;

void setup() {
    pinMode(LED_BUILTIN, OUTPUT);

    Serial.begin(115200);
    Serial.println(F("HALC Hardware Test"));
    Serial.println(F("System Ready"));
}

void loop() {
    unsigned long currentMillis = millis();

    if (currentMillis - previousMillis >= INTERVAL) {
        previousMillis = currentMillis;

        ledState = !ledState;

        digitalWrite(LED_BUILTIN, ledState);

        Serial.println(F("HALC_HEARTBEAT"));
    }
}
