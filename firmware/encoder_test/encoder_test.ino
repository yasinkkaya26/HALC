
#include <util/atomic.h>

const uint8_t CLK_PIN = 2;
const uint8_t DT_PIN = 3;
const uint8_t SW_PIN = 4;

const int STEPS_PER_CLICK = 4;
const int DIRECTION = 1;
const unsigned long DEBOUNCE_MS = 30;

volatile int16_t encoderTicks = 0;
volatile uint8_t previousState = 0;

int selectedClass = 0;
int32_t remainingTicks = 0;

bool lastButtonReading = HIGH;
bool stableButtonState = HIGH;

unsigned long lastDebounceTime = 50;

const char* const CLASS_NAMES[] = {
    "T-shirt/top",
    "Trouser",
    "Pullover",
    "Dress",
    "Coat",
    "Sandal",
    "Shirt",
    "Sneaker",
    "Bag",
    "Ankle boot"
};

// Quadrature transition table
const int8_t TRANSITIONS[16] = {
     0, -1,  1,  0,
     1,  0,  0, -1,
    -1,  0,  0,  1,
     0,  1, -1,  0
};

uint8_t readEncoderState() {
    return (digitalRead(CLK_PIN) << 1)
           | digitalRead(DT_PIN);
}

void encoderISR() {
    uint8_t currentState = readEncoderState();

    uint8_t index =
        (previousState << 2) | currentState;

    encoderTicks += TRANSITIONS[index];

    previousState = currentState;
}

void printSelection() {
    Serial.print(F("Selected class: "));
    Serial.print(selectedClass);
    Serial.print(F(" - "));
    Serial.println(CLASS_NAMES[selectedClass]);
}

void handleEncoder() {
    int16_t ticks;

    ATOMIC_BLOCK(ATOMIC_RESTORESTATE) {
        ticks = encoderTicks;
        encoderTicks = 0;
    }

    remainingTicks += ticks * DIRECTION;

    while (remainingTicks >= STEPS_PER_CLICK) {
        remainingTicks -= STEPS_PER_CLICK;

        selectedClass = (selectedClass + 1) % 10;

        printSelection();
    }

    while (remainingTicks <= -STEPS_PER_CLICK) {
        remainingTicks += STEPS_PER_CLICK;

        selectedClass = (selectedClass + 9) % 10;

        printSelection();
    }
}

void handleButton() {
    bool reading = digitalRead(SW_PIN);

    if (reading != lastButtonReading) {
        lastDebounceTime = millis();
    }

    if (millis() - lastDebounceTime >= DEBOUNCE_MS) {
        if (reading != stableButtonState) {
            stableButtonState = reading;

            if (stableButtonState == LOW) {
                Serial.print(F("CONFIRMED: "));
                Serial.println(CLASS_NAMES[selectedClass]);
            }
        }
    }

    lastButtonReading = reading;
}

void setup() {
    Serial.begin(115200);

    pinMode(CLK_PIN, INPUT_PULLUP);
    pinMode(DT_PIN, INPUT_PULLUP);
    pinMode(SW_PIN, INPUT_PULLUP);

    previousState = readEncoderState();

    attachInterrupt(
        digitalPinToInterrupt(CLK_PIN),
        encoderISR,
        CHANGE
    );

    attachInterrupt(
        digitalPinToInterrupt(DT_PIN),
        encoderISR,
        CHANGE
    );

    Serial.println(F("HALC Encoder Ready"));

    printSelection();
}

void loop() {
    handleEncoder();
    handleButton();
}
