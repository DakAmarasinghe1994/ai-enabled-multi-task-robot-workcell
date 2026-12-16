import cv2
import numpy as np


def color_det1(cropped_image):
    # Load the image
    #image = cv2.imread(cropped_image)  # Cropped Image comes via ROS topic from object detection of ZED camera
    image = cropped_image
    #cv2.imshow(image)
    
    
    """
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blurred, 50, 150)
    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    """

    # Convert the image to the HSV color space
    #hsv_image = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    hsv_image = cv2.cvtColor(image, cv2.COLOR_RGB2HSV)
    #hsv_image = image
    
    
    # Define Red
    lower_red1 = np.array([0, 100, 100])
    upper_red1 = np.array([10, 255, 255])
    lower_red2 = np.array([170, 100, 100])
    upper_red2 = np.array([180, 255, 255])

    # Define Green
    lower_green = np.array([45, 80, 20])  # 35 100 100
    upper_green = np.array([85, 255, 100])  # 85 255 255

    # Define Blue
    lower_blue = np.array([100, 100, 100])
    upper_blue = np.array([130, 255, 255])
    
    # Define Orange
    lower_orange = np.array([10, 100, 100])
    upper_orange = np.array([25, 255, 255])
    
    # Define Yellow
    lower_yellow = np.array([20, 100, 100])
    upper_yellow = np.array([30, 255, 255])
    
     # Define Grey
    lower_grey = np.array([0, 0, 150])
    upper_grey = np.array([180, 50, 255])
    
    # Define Violet
    lower_violet = np.array([125, 50, 50])
    upper_violet = np.array([160, 255, 255])
    
    # Define Black
    lower_black = np.array([0, 0, 0])
    upper_black = np.array([180, 255, 50])
    

    # Create masks for detecting the colors
    mask_red1 = cv2.inRange(hsv_image, lower_red1, upper_red1)
    mask_red2 = cv2.inRange(hsv_image, lower_red2, upper_red2)
    mask_red = cv2.bitwise_or(mask_red1, mask_red2)  # Combine the two red ranges

    mask_green = cv2.inRange(hsv_image, lower_green, upper_green)
    mask_blue = cv2.inRange(hsv_image, lower_blue, upper_blue)
    mask_orange = cv2.inRange(hsv_image, lower_orange, upper_orange)
    mask_yellow = cv2.inRange(hsv_image, lower_yellow, upper_yellow)
    mask_grey = cv2.inRange(hsv_image, lower_grey, upper_grey)
    mask_violet = cv2.inRange(hsv_image, lower_violet, upper_violet)
    #mask_black = cv2.inRange(hsv_image, lower_black, upper_black)
    
    
    # --- Morphological cleanup
    kernel = np.ones((5, 5), np.uint8)
    mask_red = cv2.morphologyEx(mask_red, cv2.MORPH_OPEN, kernel)
    mask_red = cv2.morphologyEx(mask_red, cv2.MORPH_CLOSE, kernel)
    mask_green = cv2.morphologyEx(mask_green, cv2.MORPH_OPEN, kernel)
    mask_green = cv2.morphologyEx(mask_green, cv2.MORPH_CLOSE, kernel)
    mask_blue = cv2.morphologyEx(mask_blue, cv2.MORPH_OPEN, kernel)
    mask_blue = cv2.morphologyEx(mask_blue, cv2.MORPH_CLOSE, kernel)
    mask_orange = cv2.morphologyEx(mask_orange, cv2.MORPH_OPEN, kernel)
    mask_orange = cv2.morphologyEx(mask_orange, cv2.MORPH_CLOSE, kernel)
    mask_yellow = cv2.morphologyEx(mask_yellow, cv2.MORPH_OPEN, kernel)
    mask_yellow = cv2.morphologyEx(mask_yellow, cv2.MORPH_CLOSE, kernel)
    mask_grey = cv2.morphologyEx(mask_grey, cv2.MORPH_OPEN, kernel)
    mask_grey = cv2.morphologyEx(mask_grey, cv2.MORPH_CLOSE, kernel)
    mask_violet = cv2.morphologyEx(mask_violet, cv2.MORPH_OPEN, kernel)
    mask_violet = cv2.morphologyEx(mask_violet, cv2.MORPH_CLOSE, kernel)
    #mask_black = cv2.morphologyEx(mask_black, cv2.MORPH_OPEN, kernel)
    #mask_black = cv2.morphologyEx(mask_black, cv2.MORPH_CLOSE, kernel)
    
    
    
    red_pixels = cv2.countNonZero(mask_red)
    green_pixels = cv2.countNonZero(mask_green)
    blue_pixels = cv2.countNonZero(mask_blue)
    orange_pixels = cv2.countNonZero(mask_orange)
    yellow_pixels = cv2.countNonZero(mask_yellow)
    grey_pixels = cv2.countNonZero(mask_grey)
    violet_pixels = cv2.countNonZero(mask_violet)
    #black_pixels = cv2.countNonZero(mask_black)

    
    """
    # Apply the masks to find regions of each color
    result_red = cv2.bitwise_and(image, image, mask=mask_red)
    result_green = cv2.bitwise_and(image, image, mask=mask_green)
    result_blue = cv2.bitwise_and(image, image, mask=mask_blue)
    # Find contours for each mask to detect tools
    contours_red, _ = cv2.findContours(mask_red, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    contours_green, _ = cv2.findContours(mask_green, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    contours_blue, _ = cv2.findContours(mask_blue, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    """

    # Initialize the variable to store the detected color
    detected_color = "Unknown"
    
    if red_pixels > 1000: #Default 500
         detected_color = "Red"
         
    if green_pixels > 1000:
         detected_color = "Green"
         
    if blue_pixels > 1000:
         detected_color = "Blue"
         
    if orange_pixels > 1000:
         detected_color = "Orange"
         
    if yellow_pixels > 1000:
         detected_color = "Yellow"
         
    if grey_pixels > 1000:
         detected_color = "Grey"
         
    if violet_pixels > 1000:
         detected_color = "Violet"
         
    #if black_pixels > 1000:
         #detected_color = "Black"
    

    """
    # Check which color has the largest contour area
    # Checking red color
    for contour in contours_red:
        if cv2.contourArea(contour) > 500:  # This can be changed, def 500
            detected_color = "Red"
            break

    # Checking green color
    for contour in contours_green:
        if cv2.contourArea(contour) > 500:  # This can be changed, def 500
            detected_color = "Green"
            break

    # Checking blue color
    for contour in contours_blue:
        if cv2.contourArea(contour) > 500:  # This can be changed, def 500
            detected_color = "Blue"
            break
    """

    #print(f"The tool color is: {detected_color}")
    return detected_color
    
    
    """
    # Draw bounding box and display the result
    if detected_color:
        print(f"The tool color is: {detected_color}")

        # Choose the right contours to draw a bounding box around the tool
        if detected_color == "Red":
            contours = contours_red
        elif detected_color == "Green":
            contours = contours_green
        elif detected_color == "Blue":
            contours = contours_blue

        for contour in contours:
            if cv2.contourArea(contour) > 500:  # Ignore small contours
                # Get bounding box
                x, y, w, h = cv2.boundingRect(contour)
                cv2.rectangle(image, (x, y), (x + w, y + h), (0, 255, 0), 2)  # Draw a green rectangle around the tool
    else:
        print("Unknown Color")
    """
    
    
"""

import pyzed.sl as sl
import cv2
import numpy as np

# Initialize ZED camera
zed = sl.Camera()
init_params = sl.InitParameters()
# ... configure init_params ...
zed.open(init_params)

# Enable object detection
obj_det_params = sl.ObjectDetectionParameters()
# ... configure obj_det_params ...
zed.enable_object_detection(obj_det_params)

# Grab a frame and retrieve objects
if zed.grab() == sl.ERROR_CODE.SUCCESS:
    # Retrieve image
    image_zed = sl.Mat()
    zed.retrieve_image(image_zed, sl.VIEW.LEFT)
    image_ocv = image_zed.get_data() # Convert to OpenCV format

    # Retrieve objects
    objects = sl.Objects()
    zed.retrieve_objects(objects)

    for obj in objects.object_list:
        if obj.tracking_state == sl.OBJECT_TRACKING_STATE.OK:
            # Get 2D bounding box
            x_min, y_min = int(obj.bounding_box_2d[0][0]), int(obj.bounding_box_2d[0][1])
            x_max, y_max = int(obj.bounding_box_2d[2][0]), int(obj.bounding_box_2d[2][1])

            # Extract ROI
            object_roi = image_ocv[y_min:y_max, x_min:x_max]

            # Convert to HSV for color analysis (optional, but recommended for color segmentation)
            hsv_roi = cv2.cvtColor(object_roi, cv2.COLOR_BGR2HSV)

            # Example: Calculate average color
            average_color_bgr = np.mean(object_roi, axis=(0, 1))
            print(f"Object ID: {obj.id}, Average Color (BGR): {average_color_bgr}")

            # Example: Simple color segmentation for red objects
            # lower_red = np.array([0, 100, 100])
            # upper_red = np.array([10, 255, 255])
            # mask = cv2.inRange(hsv_roi, lower_red, upper_red)
            # red_pixels = cv2.countNonZero(mask)
            # if red_pixels > some_threshold:
            #     print(f"Object ID: {obj.id} is likely red.")

# Close the camera
zed.close()

"""
