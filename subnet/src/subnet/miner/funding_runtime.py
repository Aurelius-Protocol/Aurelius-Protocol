"""Reviewed SN37 funding identities shared by terms validation and chain execution.

Code pins are the node's :code storage hashes (BLAKE2b-256), not raw WASM SHA256.
The pins match the captured metadata and reviewed funding codecs. Unknown runtimes need
their own review before they can authorize a purchase.
"""

RUNTIME_PROFILES = {
    475: (
        "e181ddacd13d1050e82a2afea8e58ba5d3fc84504fa92d2884c91df8c9dd8020",
        "0x557634c8c31bc639ea6552e297dcfb781cd7d9bdd491a5352c151305db33d3a0",
    ),
    477: (
        "1d9a056217f440400df497ad70d4a6a6148abc19871d1b28e52464c507c11260",
        "0x18b52484d9c5d7523f704c86b17b2ab959fffbc6edb6766a77e9877f0ad19387",
    ),
    479: (
        "075ee9614fee27fb83a44bda737f6803bd3f6642d57ab492321aa47dad359080",
        "0x44e952fd1cebe9bd15c0c55cee6e1d7c6c97b44d941b79127343118dbbd342bc",
    ),
    481: (
        "4dc0d25bc11d1ea15118b433ba34e78f40ae2bfbaa188757e6f67f0a3240266a",
        "0x5fb504c1c793a3ddb5456f189ddef98b5146853aea6ff998501f1b6c6eb720bc",
    ),
    488: (
        "66804d7b7f326f3285f900a1533df30c17ffa1d2855a5c3f3559ae05471446b7",
        "0x3147daab804046184359d8a929cb333d75f490323b9e1327887a172c64eafa94",
    ),
    497: (
        "d54cab26911b8c2d840b5bc0534945e43d43cf7be23266d5100f9c0c64ecdd4e",
        "0x1ef826aebed0d77300b7da09d4e3b23ad507317d72c8c01d827537643dbf2c15",
    ),
    498: (
        "119aa43beb044dd758daf0630d8d301ab266170b2ae3d558b46f24e2cb16c8c6",
        "0x40d46b2ecf0242659b043822302ba9a9932ef7839bf65ef349706747c911121d",
    ),
    502: (
        "df0562612bef33d6f1351366781be4868cd01b9182cac785d218f0aefa16263a",
        "0x75c89480832a120dff0163a2abca837efd5b6ed6ea9da3e23ddb8efefff949d3",
    ),
    508: (
        "c2a196289e8a289a9880fffdd0144900b7dcd28a80d6c9d4ba1808265de4d528",
        "0xfff89d91c8b0ad16124429cdfff864269a27cf135a4b5bd572f0890cd73ae9e9",
    ),
    509: (
        "1023f28c13fdfbc49e0915370274fa1f281f7247a83823b8ef5f7d4a90843331",
        "0x88e1ca4c20acfa9b632874d0368cc03305d3de7bae5869fd68e63938287ead98",
    ),
    600: (
        "92f6e8738897bd3b42f9d01e0770b5226f9ec4fc1715a8c5d68ea94ece89a617",
        "0x334855c0480954ea8f29ec080bf073fc6df55448b8a37c581de2983472f18a27",
    ),
}

# The transaction version is part of a runtime's code, and the coldkey signs it inside every
# funding transfer. Each reviewed runtime carries the version its capture recorded: 1 through
# runtime488, 2 for 497 and 498, and 3 for 502, 508, 509 and 600. A chain, a retained intent or a
# server that names another version for one of these runtimes is refused.
RUNTIME_TRANSACTION_VERSIONS = {
    475: 1,
    477: 1,
    479: 1,
    481: 1,
    488: 1,
    497: 2,
    498: 2,
    502: 3,
    508: 3,
    509: 3,
    600: 3,
}
