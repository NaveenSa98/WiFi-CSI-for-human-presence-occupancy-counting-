/*
 * sr_status.h - return codes shared by the SmartRoomSense C components.
 */
#ifndef SR_STATUS_H
#define SR_STATUS_H

#define SR_OK          0
#define SR_ERR_ARG    -1   /* NULL pointer, wrong model kind or an out-of-range argument */
#define SR_ERR_INPUT  -2   /* input data that cannot be processed (NaN, no signal, time going backwards) */
#define SR_ERR_MODEL  -3   /* inconsistent model arrays or configuration */

#endif /* SR_STATUS_H */
