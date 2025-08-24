import qrcode
qr = qrcode.QRCode(
    version=4,
    box_size=10,
    border= 1,
)
qr.add_data('heshhhiiimmmaaammmaaaddeeeiiitt')
qr.make()
img = qr.make_image(fill_color="red",back_color="white")
img.save('mycode.png')
print('qrcode created and saved in the current directory')