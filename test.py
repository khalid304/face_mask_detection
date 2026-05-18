import cv2
import torch
import torch.nn as nn
from torchvision import transforms
from PIL import Image


# ==========================
# DEVICE
# ==========================

device = torch.device(
    "cuda" if torch.cuda.is_available()
    else "cpu"
)

print("Device:", device)


# ==========================
# MODEL
# SAME AS TRAINING MODEL
# ==========================

class FaceMaskCNN(nn.Module):

    def __init__(self):
        super(FaceMaskCNN, self).__init__()

        # Feature Extraction Part
        self.conv_layers = nn.Sequential(

            # 1st Conv Layer
            nn.Conv2d(
                in_channels=3,
                out_channels=32,
                kernel_size=3,
                padding=1
            ),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2),

            # 2nd Conv Layer
            nn.Conv2d(
                in_channels=32,
                out_channels=64,
                kernel_size=3,
                padding=1
            ),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2),

            # 3rd Conv Layer
            nn.Conv2d(
                in_channels=64,
                out_channels=128,
                kernel_size=3,
                padding=1
            ),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2)
        )

        # Classification Part
        self.fc_layers = nn.Sequential(

            nn.Flatten(),

            nn.Linear(
                128 * 16 * 16,
                128
            ),

            nn.ReLU(),

            nn.Dropout(0.5),

            nn.Linear(
                128,
                2
            )
        )

    def forward(self, x):

        x = self.conv_layers(x)
        x = self.fc_layers(x)

        return x


# ==========================
# LOAD MODEL
# ==========================

model = FaceMaskCNN().to(device)

model.load_state_dict(
    torch.load(
        "face_mask_model.pth",
        map_location=device
    )
)

model.eval()

print("Model Loaded Successfully")


# ==========================
# TRANSFORM
# SAME AS TRAINING
# ==========================

transform = transforms.Compose([

    transforms.Resize((128, 128)),

    transforms.ToTensor()
])


# ==========================
# LABELS
# ==========================

classes = [
    "with_mask",
    "without_mask"
]


# ==========================
# CAMERA START
# ==========================

cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Camera Not Working")
    exit()

print("Press Q to Exit")


# ==========================
# LIVE DETECTION
# ==========================

while True:

    ret, frame = cap.read()

    if not ret:
        break

    # BGR → RGB
    rgb_frame = cv2.cvtColor(
        frame,
        cv2.COLOR_BGR2RGB
    )

    # Convert to PIL Image
    image = Image.fromarray(
        rgb_frame
    )

    # Transform
    image = transform(image)

    # Add Batch Dimension
    image = image.unsqueeze(0)

    image = image.to(device)

    # Prediction
    with torch.no_grad():

        output = model(image)

        probabilities = torch.softmax(
            output,
            dim=1
        )

        confidence, pred = torch.max(
            probabilities,
            1
        )

    label = classes[
        pred.item()
    ]

    confidence_score = (
        confidence.item() * 100
    )

    text = (
        f"{label} "
        f"{confidence_score:.2f}%"
    )

    # Put Text on Screen
    cv2.putText(
        frame,
        text,
        (20, 50),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (0, 255, 0),
        2
    )

    # Show Camera
    cv2.imshow(
        "Face Mask Detection",
        frame
    )

    # Press Q to Exit
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break


# ==========================
# CLOSE CAMERA
# ==========================

cap.release()
cv2.destroyAllWindows()