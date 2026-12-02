#include "servo_indicator.h"

#include <stdbool.h>
#include "driver/gpio.h"
#include "driver/ledc.h"
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"

#define SERVO_PWM_HZ 50u
#define SERVO_PERIOD_US 20000u
#define SERVO_DUTY_BITS 15u
#define SERVO_MIN_PULSE_US 1000u
#define SERVO_MAX_PULSE_US 2000u
#define SERVO_MAX_MOTION_MS 1000u

static bool ready;
static uint16_t neutral_us;
static uint16_t motion_us;

static uint32_t duty_for_pulse(uint16_t pulse_us)
{
    return ((uint32_t)pulse_us * (1u << SERVO_DUTY_BITS) + SERVO_PERIOD_US / 2u)
           / SERVO_PERIOD_US;
}

esp_err_t servo_indicator_init(const ServoIndicatorConfig *config)
{
    if (ready || !config || !GPIO_IS_VALID_OUTPUT_GPIO(config->signal_gpio) ||
        config->neutral_pulse_us < SERVO_MIN_PULSE_US ||
        config->neutral_pulse_us > SERVO_MAX_PULSE_US ||
        config->motion_pulse_us < SERVO_MIN_PULSE_US ||
        config->motion_pulse_us > SERVO_MAX_PULSE_US ||
        config->motion_pulse_us == config->neutral_pulse_us) {
        return ESP_ERR_INVALID_ARG;
    }
    ledc_timer_config_t timer = {
        .speed_mode = LEDC_LOW_SPEED_MODE,
        .timer_num = LEDC_TIMER_0,
        .duty_resolution = LEDC_TIMER_15_BIT,
        .freq_hz = SERVO_PWM_HZ,
        .clk_cfg = LEDC_AUTO_CLK,
    };
    esp_err_t result = ledc_timer_config(&timer);
    if (result != ESP_OK) return result;

    ledc_channel_config_t channel = {
        .gpio_num = config->signal_gpio,
        .speed_mode = LEDC_LOW_SPEED_MODE,
        .channel = LEDC_CHANNEL_0,
        .intr_type = LEDC_INTR_DISABLE,
        .timer_sel = LEDC_TIMER_0,
        .duty = duty_for_pulse(config->neutral_pulse_us),
        .hpoint = 0,
    };
    result = ledc_channel_config(&channel);
    if (result != ESP_OK) return result;
    neutral_us = config->neutral_pulse_us;
    motion_us = config->motion_pulse_us;
    ready = true;
    return ESP_OK;
}

esp_err_t servo_indicator_stop(void)
{
    if (!ready) return ESP_ERR_INVALID_STATE;
    return ledc_set_duty_and_update(LEDC_LOW_SPEED_MODE, LEDC_CHANNEL_0,
                                    duty_for_pulse(neutral_us), 0);
}

esp_err_t servo_indicator_pulse_once(uint32_t duration_ms)
{
    if (!ready) return ESP_ERR_INVALID_STATE;
    if (duration_ms == 0 || duration_ms > SERVO_MAX_MOTION_MS)
        return ESP_ERR_INVALID_ARG;
    esp_err_t result = ledc_set_duty_and_update(LEDC_LOW_SPEED_MODE,
                                                 LEDC_CHANNEL_0,
                                                 duty_for_pulse(motion_us), 0);
    if (result != ESP_OK) return result;
    vTaskDelay(pdMS_TO_TICKS(duration_ms));
    return servo_indicator_stop();
}
