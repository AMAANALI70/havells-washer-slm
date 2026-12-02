#pragma once

#include <stdint.h>
#include "esp_err.h"

/* A continuous SG90 is used only as a short accepted-command indicator.
 * The caller must provide a verified output GPIO and bench-calibrated pulses.
 * This interface cannot set or measure washing-machine RPM.
 */
typedef struct {
    int signal_gpio;
    uint16_t neutral_pulse_us;
    uint16_t motion_pulse_us;
} ServoIndicatorConfig;

esp_err_t servo_indicator_init(const ServoIndicatorConfig *config);
esp_err_t servo_indicator_pulse_once(uint32_t duration_ms);
esp_err_t servo_indicator_stop(void);

